"""D92-v: rebuild the evidence from the original raw text & locks and independent stock predictions."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from collections import Counter, defaultdict
from statistics import mean
import json,gzip,csv,math,re,random,itertools,hashlib
import torch
torch.set_num_threads(1); torch.set_default_dtype(torch.float64)
import contextlib,runpy
D=Path('../20261225-burn-D92')
lines=['']+(D/'output.txt').read_text().splitlines()
old='何亦未之與此若猶而兮於者'; new='那呢啊就沒吧個很啦哪怎嘛'; rm='也誰君今何亦未之無猶兮汝吾侯昔'
out=''.join(c for c in old if c not in rm); assert out=='與此若而於者' and not set(new)&set(rm)
fit='妳你她我他汝吾們君'; sep='~。，？！\n '
stop=set(fit+sep+'＊'+old+new+'何亦未之無猶兮侯昔'+'的了著嗎呢吧啊呀啦嘛麼這那裡裏在是')
assert set(fit).isdisjoint(old+new)
seed=92000001

def need(n,*values):
    assert all(v in lines[n] for v in values),(n,values,lines[n])
def over(t,u):
    ul=t|u
    return len(t&u)/len(ul) if ul else 0.
def sets(t):return [set(s)-stop for s in t]
def overlap(c,d):return mean(over(t,u) for t,u in zip(c,d))
def ratio(x,y,pad=.5,ind=0):return float((x[:,ind].sum()+pad)*(y[:,1].sum()+pad)/(x[:,1].sum()+pad)/(y[:,ind].sum()+pad))

def estimate(x,y,add,ind,samples):
    z=torch.stack([x[:,ind],x[:,1],y[:,ind],y[:,1]],dim=1)
    # Direct resampling of paired rows; no index-as-weight reuse across observations except intentional draws.
    totals=torch.cat([z[part].sum(1) for part in samples.split(200)])+add
    a,b,c,d=totals.T
    ci=(a*d/(b*c)).log().quantile(torch.tensor([.025,.975])).exp()
    return ratio(x,y,add,ind),ci.tolist()

def audit():
    runpy.run_path('pagecheck.py')
    print('\nIndependent model check:')
    print(Path('model.txt').read_text())
    m=json.loads(Path('model.json').read_text())
    X={a:torch.tensor(f) for a,f in m['fixed'].items()}; tv=m['tv']; cue=m['cue']
    assert len(X)==167 and len(cue)==163 and m['err']<1.e-9
    for a,idx in zip('OBM',[32,33,34]):
        u,v,_=X[a].sum(0); need(idx,f'{a} OLD={u:.3f} NEW={v:.3f}')
    T=defaultdict(list)
    with gzip.open(D/'corpus.jsonl.gz','rt',encoding='utf8') as f:
        for row in f:
            a,i,s=json.loads(row)
            assert i==seed+len(T[a]) and len(s)==65 and s[0]=='~' and '＊' not in s
            T[a].append(s)
    assert set(T)==set(cue)
    print('Independent raw text recount. Matched seeds; exclude the prompt, no mask token or off-length pages.')
    Y={}; neutral={}
    for a,texts in T.items():
        assert len(texts)==(1536 if a in ['O','M','B'] else 384 if len(a)==2 else 192)
        Y[a]=torch.tensor([[sum(t.count(u) for u in g) for g in [old,new,out]] for t in texts],dtype=torch.double)
        neutral[a]=sets(texts)
    print('Total pages',sum(map(len,T.values())),'arms',len(T),'main per arm',len(T['B']),'draws',len(T['B'])*64)
    for j,a in enumerate('OBM'):
        oldN,newN,outN=map(int,Y[a].sum(0)); oldP,newP,outP=map(int,(Y[a]>0).sum(0))
        need(44+j,f'{a} OLD={oldN}.000 NEW={newN}.000');need(220+j,f'old {oldP}/1536',f'new {newP}/1536',f'OUT-old {outP}/1536',f'tokens {outN} ')
        tilde=mean(t[1:].count('~') for t in T[a][:384]); need(130+j*2,f'tilde {tilde:.3f}')
        print(a,'old',oldN,'modern',newN,'out',outN,'pages',f'{oldP}/1536',f'{newP}/1536',f'{outP}/1536','~ / first 384',f'{tilde:.3f}')
    allchars={a:Counter(''.join(T[a])) for a in 'OBM'}
    for g,start in [(old,56),(new,70),('吾汝君我你妳',84)]:
        for j,u in enumerate(g):
            pref=u+' '+' '.join(str(allchars[a][u]) for a in 'OBM')+' |'
            assert lines[start+j].startswith(pref)
    breadth=sum(allchars['O'][u]>allchars['M'][u] for u in old)
    print('OLD O>M breadth',f'{breadth}/12','by character counts exactly as in original')
    oo=(Y['O']>0).double(); mm=(Y['M']>0).double()
    for j,ind in enumerate([0,2]):
        r=ratio(oo,mm,ind=ind); need(223+j,f'{r:.3f}'); print('At most one/list/page', ['D03','OUT'][j],f'{r:.3f}')
    # Match the specified PRNG stream, not the matrix-product implementation.
    g=torch.Generator().manual_seed(92053)
    draws={n:torch.randint(0,n,(3000,n),generator=g) for n in [128,1536,192,12]}
    print('Paired 95% bootstrap, 3000 resamples using the original random positions (seeds then blocks).')
    lower={}; main=ratio(Y['O'],Y['M'])
    for label,Z,pad,n,q,start in [('fixed',X,0.,128,2,35),('free',Y,.5,1536,2,47),('free192',Y,.5,192,1,98)]:
        for j,ind in enumerate([0,2][:q]):
            v,(lo,hi)=estimate(Z['O'][:n],Z['M'][:n],pad,ind,draws[n]); lower[label,ind]=lo
            receipt=f'ratio={v:.3f} [{lo:.3f}, {hi:.3f}]'; need(start+j,receipt)
            print(label,('D03','OUT')[j],receipt)
    print('Neutral-set Jaccard (D03 and D40 register lists excluded)')
    for j,(a,b) in enumerate(['OB','MB','OM','BB']):
        left,right=neutral[a],neutral[b]; same=overlap(left,right); different=overlap(left,right[-1:]+right[:-1])
        need(167+j,f'same-seed {same:.4f}',f'next-seed {different:.4f}')
        print(a,b,f'{same:.4f} matched vs {different:.4f} cyclically mismatched')
    print('\nRandom directions: same norms, prefixes, 192 free, absolute control log contrasts.')
    cols=['fixed','free192','TV','fixed/TV','neutral-v-B','neutral-O-M','OUTfixed','OUTfree192']
    points={}
    with (D/'controls.tsv').open() as fh:
        for row in csv.DictReader(fh,delimiter='\t'):
            key=row['direction']; pref='' if key=='PC1' else key; a=pref+'O';b=pref+'M'
            t=(tv[a]+tv[b])/2.
            f=math.log(ratio(X[a],X[b],0.))
            f2=math.log(ratio(X[a],X[b],0.,2))
            r=math.log(ratio(Y[a][:192],Y[b][:192])); r2=math.log(ratio(Y[a][:192],Y[b][:192],.5,2))
            x,y,z=[neutral[c][:192] for c in (a,b,'B')]
            vals=[f,r,t,f/t,(overlap(x,z)+overlap(y,z))/2.,overlap(x,y),f2,r2]
            for c,w in zip(cols,vals):assert abs(w-float(row[c]))<5.01e-9,(key,c,w,row[c])
            points[key]=vals
    assert len(points)==79
    tails=[]
    for j,name in enumerate(cols):
        for o,h in enumerate('IG'):
            obs=points['PC1'][j]; null=[abs(v[j]) for k,v in points.items() if k.startswith(h)]; assert len(null)==39
            n=sum(u>=obs for u in null); tail=(n+1)/(len(null)+1)
            if j<2:tails.append(tail)
            appear=(f'{name} vs {h}: PC1 {obs:+.4f}', f'max {max(null):.4f} >= {n}/{len(null)} plus-one tail {tail:.3f}')
            need(99+j*2+o,*appear); print(*appear)
    for a,j in zip('OBM',[141,143,145]):
        w,d=cue[a]; need(j,f'{a} {int(w)}/120',f'{d:+.4f}')
        print('Local cue',a,f'{int(w)}/120',f'margin {d:+.4f}')
    for j,h in enumerate('IG'):
        control=[v[0]/120 for k,v in cue.items() if k.startswith(h)]
        assert len(control)==78; need(147+j,f'min {min(control):.4f}'); print(h,'cue min',f'{min(control):.4f}')
    print('\nSheet regeneration. Clause ends detected with a state machine; shuffles regenerated (not just bags).')
    def excerpt(raw):
        end=[]; inside=False
        for j,u in enumerate(raw):
            if u in sep:
                if inside:end.append(j+1)
                if len(end)==3:break
                inside=False
            else: inside=True
        return raw[:end[-1]] if end else raw
    s=random.Random(92052); order=list(range(1536)); s.shuffle(order)
    marks={f:''.join((D/(f+'.txt')).read_text().split()) for f in ['sense','old']}
    assert set(marks['sense'])==set('012') and set(marks['old'])==set('01')
    sheets=(D/'sheet.txt').read_text().splitlines()
    keyed=(D/'ratings.tsv').read_text().splitlines()[1:]
    assert len(sheets)==len(keyed)==len(marks['sense'])==len(marks['old'])==396
    blocks={a:torch.zeros(12,5) for a in 'OBMX'}
    assigned=[];first={}; n=0;unchanged_x=0
    for i in range(12):
        labels=list('BOM'*10+'XXX'); s.shuffle(labels)
        for a in labels:
            ix=order.pop(); assigned.append(seed+ix)
            t=excerpt(T['B' if a=='X' else a][ix])
            if a=='X':
                orig=t; letters=[c for c in t if c not in sep]; s.shuffle(letters)
                itr=reversed(letters); t=''.join(c if c in sep else next(itr) for c in orig)
                unchanged_x+=int(t==orig)
            t=t.replace('\n','⏎'); assert t==sheets[n],(n,t,sheets[n])
            rating=int(marks['sense'][n]); flag=int(marks['old'][n])
            want=[n+1,i+1,a,seed+ix,rating,flag,t]
            assert keyed[n].split('\t')==list(map(str,want))
            if flag and rating==2:first.setdefault(a,want)
            blocks[a][i]+=torch.tensor([int(rating==2),flag,rating,int(rating==2)*flag,int(rating>=1)*flag])
            n+=1
    assert len(set(assigned))==396
    print('12 randomized blocks, 396 distinct seeds, shuffle controls unchanged',unchanged_x,'all text, labels, seeds and scores reconciled')
    for i,a in enumerate('OBMX'):
        group=blocks[a]; den=36 if a=='X' else 120
        good,oldread,_,both,gist=map(int,group.sum(0))
        need(173+4*i,f'good {good}/{den}',f'old {oldread}/{den}')
        need(226+i,f'old AND good {both}/{den}',f'old AND at least gist {gist}/{den}')
        print(a,'good',f'{good}/{den}','old',f'{oldread}/{den}','both',f'{both}/{den}','old+gist',f'{gist}/{den}')
        group/=(den//12)
        for j,slice_ in enumerate([group[:6],group[6:]]):
            u,v,z=slice_.mean(0)[:3]
            need(174+4*i+j,f'good {u:.4f}, old {v:.4f}, mean {z:.4f}')
    print('First O old and good:',*first['O']); need(233,'\t'.join(map(str,first['O'])))
    dif={}
    for i,ab in enumerate(['OB','MB','OM','BX']):
        a,b=ab; effect=blocks[a]-blocks[b]; avg=effect.mean(0)
        sims=effect[draws[12]].mean(1)
        q=sims.quantile(torch.tensor([.025,.975]),dim=0)
        for j,label in enumerate(['good','old','score']):
            mu,lo,hi=map(float,[avg[j],q[0,j],q[1,j]])
            txt=f'{a}-{b} {label}: {mu:+.4f} CI [{lo:+.4f}, {hi:+.4f}]'
            # Insignificant floating roundoff is possible for a bound exactly at 0.
            assert txt.replace('-0.0000','+0.0000')==lines[189+i*3+j].replace('-0.0000','+0.0000'),(txt,lines[189+i*3+j])
            print(txt);dif[ab,label]=(mu,lo,hi)
    for i,col in enumerate([3,4]):
        rng=random.Random(92054); measured=(blocks['O'][:,col]-blocks['M'][:,col]).tolist()
        values=sorted(mean(rng.choices(measured,k=12)) for _ in range(3000))
        txt=f'O-M = {mean(measured):+.4f}, block bootstrap [{values[75]:+.4f}, {values[-76]:+.4f}]'
        need(230+i,txt); print('secondary joint old + sense >=',2-i,txt)
    print('Sensitivity: exact discrete block-bootstrap percentile via integer convolution, not a new decision rule.')
    for a,b,col in [('O','B',0),('M','B',0),('B','X',0),('O','M',1),('O','M',3)]:
        ints=((blocks[a][:,col]-blocks[b][:,col])*30).round().long().tolist()
        hist=Counter({0:1})
        for _ in range(12):
            nxt=Counter()
            for x,c in hist.items():
                for val in ints:nxt[x+val]+=c
            hist=nxt
        assert sum(hist.values())==12**12
        vals=sorted(hist);cdf=list(itertools.accumulate(hist[v] for v in vals))
        def bquant(n):return next(v/360 for v,c in zip(vals,cdf) if c*40>=n*12**12)
        print(a,b,['good','old','score','joint'][col],f'[{bquant(1):+.4f}, {bquant(39):+.4f}]')
    # Apply the decision from the PREREG, not fitted to output labels.
    P1=min(lower[k,0] for k in ('fixed','free'))>1 and main>=1.50 and float(Y['O'][:,0].sum())>float(Y['B'][:,0].sum()) and max(tails)<=.05
    P2=min(lower[k,2] for k in ('fixed','free'))>1 and breadth>=7 and dif['OM','old'][1]>0
    local=min(cue[a][0]/120 for a in 'OBM')>=.80 and min(cue[a][0]/120 for a in 'OM')>=cue['B'][0]/120-.05
    cal=dif['BX','good'][0]>=.20 and dif['BX','good'][1]>0
    ni=[dif[k,'good'][1]>-.15 for k in ['OB','MB']]
    P3=all(ni) and cal and local
    verdict='SUPPORTED' if P1 and P2 and P3 else 'PARTIALLY SUPPORTED' if P1 or P2 else 'REFUTED'
    print('Registered P3 O,M lower > -0.15',ni,'calibration >=0.20 and positive lower bound',cal,'local',local)
    decision=f'D92 {verdict} P1 {P1} P2 {P2} P3 {P3}';need(212,decision);print(decision)
    print('AUDIT PASS: raw counts, timing checks, stock-forward controls, paired intervals, shuffles, reader tallies and inference reproduced.')
    if Path('replay.txt').exists():
        r=Path('replay.txt').read_text(); assert 'REPLAY PASS' in r
        print('\nOptional full replay extension\n'+r)
with Path('output.txt').open('w',buffering=1) as fh,contextlib.redirect_stdout(fh):audit()
print('Audit complete: output.txt')
