"""From strings to per-poem sufficient statistics. No model code here."""
from typing import NamedTuple
from itertools import pairwise
import torch

IMAGES='月花春青日白風天輕晚夜枝雨落冬梨秋葉水雪光紅流朵吹雲空星霜舟冷山飛寒夏塵依荷桃香淚蝶漢潮樹煙草木橋江滴'
PERSONS='我你妳君'
STOPS='。？！\n，~'
IGNORED=STOPS+' ＊'
D=torch.float64

class Clause(NamedTuple):
    start:int
    done:bool
    words:int
    imgs:int
    ppl:int
    lead:int

    def type(self):
        return int(self.imgs>0)-int(self.ppl>0) # 1, -1 or unusable (0)


def parse(text):
    """Yield (list of clauses, closed by tilde). Index 0 is the prompt."""
    stanza=[]; start=0; words=imgs=ppl=0
    for pos,ch in enumerate(text+'\0'):
        if ch==' ':continue
        if ch not in STOPS+'\0':
            if not words:start=pos
            words+=1; imgs+=ch in IMAGES; ppl+=ch in PERSONS
            continue
        if words:
            stanza.append(Clause(start,ch!='\0',words,imgs,ppl,int(text[start] in IMAGES)))
            words=imgs=ppl=0
        if ch in '~\0' and stanza:
            yield stanza,(ch=='~')
            stanza=[]


def parsecheck():
    assert len(set(IMAGES))==51 and len(set(PERSONS))==4 and not(set(IMAGES)&set(PERSONS))
    poem='~  月 雨。你？ 風， 君！~花\n我你。~春'
    st=list(parse(poem))
    assert st==[([Clause(3,True,2,2,0,1),Clause(7,True,1,0,1,0),Clause(10,True,1,1,0,1),Clause(13,True,1,0,1,0)],True),([Clause(16,True,1,1,0,1),Clause(18,True,2,0,2,0)],True),([Clause(22,False,1,1,0,1)],False)],st
    z,exposed,_,_=one(poem,True)
    assert z['totals']==[3,7,6,1,1] and z['pairs']==[3,1,0,1] and exposed==[2,2,2,2]
    assert z['trajectory']==[2,2,0,1,0,1,1,1,0,1,0,1]
    assert list(parse('~~ ~~。 \n~我月~'))==[([Clause(9,True,2,1,1,0)],True)]


def addword(row,idx,c):
    row[idx]+=c.words; row[idx+1]+=c.imgs; row[idx+2]+=c.ppl


def one(text,exact=False):
    groups=list(parse(text)); flat=[c for st,_ in groups for c in st]
    points=[0]*48
    exactcounts=[0]*320 if exact else []
    trend=[0]*12; pairs=[0]*4
    overall=[0]*4; later=[0]*4
    reset=[0]*9; arc=[0]*6
    sites=([],[])
    closed=[s for s,b in groups if b]
    if len(closed)>1:
        for offset,part in ((0,closed[0]),(3,closed[-1])):
            for c in part:addword(arc,offset,c)
    long=0; breaks=0
    def pair(a,b,k):
        if a.type()*b.type()==-1: pairs[k+int(a.type()<0)]+=1
    for r,(s,finished) in enumerate(groups):
        front=s[0]
        for j,c in enumerate(s):
            col=0 if j==0 else 2
            h=((c.start-1)//10)*6+col
            points[h]+=1; points[h+1]+=c.lead
            if exact and r:
                idx=(c.start-1)*4+col
                exactcounts[idx]+=1; exactcounts[idx+1]+=c.lead
            if j and text[c.start-1]=='。': sites[0].append(c.start)
            if not j and c.start>=2 and text[c.start-2:c.start]=='。~': sites[1].append(c.start)
        complete=s if s[-1].done else s[:-1]
        if len(complete)>=4:
            long+=1
            for j,c in enumerate(complete[:4]):addword(trend,3*j,c)
        for a,b in pairwise(complete): pair(a,b,0)
        if r and front.done:
            prev=groups[r-1][0]
            pair(prev[-1],front,2)
            if len(prev)>=2:
                breaks+=1
                for idx,c in enumerate((prev[0],prev[-1],front)): addword(reset,3*idx,c)
        if len(complete)>1 and not front.ppl:
            x,y=front.lead,int(complete[1].ppl>0)
            for v in ((overall,later) if r else (overall,)):
                v[0]+=1; v[1]+=x; v[2]+=y; v[3]+=x*y
    avg=sum(c.lead for c in flat)/len(flat) if flat else 0.
    for h in range(0,48,6):
        points[h+4]=points[h]*avg; points[h+5]=points[h+2]*avg
    totals=[len(groups),len(flat),sum(c.done for c in flat),long,breaks]
    table={'totals':totals,'bins':points,'trajectory':trend,'pairs':pairs,'exposure':overall,'sub':later,'relation':reset,'arc':arc,'arcN':[int(len(closed)>=2)]}
    if exact: table['exact']=exactcounts
    return table,overall,later,sites


def overlap(a):
    """Per poem: D47 numerator, self-inclusive null and proper overlap contrasts."""
    n,m,k,b=a.T; den=n.clamp_min(1)
    mixed=((m>0)&(n>m)).to(D)
    return torch.stack([n*(n>=2),(n>=2).to(D),b*(n>=2),m*k/den*(n>=2),
                        mixed,mixed*n,b*(n-m)/den,(k-b)*m/den,m*(n-m)/den,
                        b*(n-m-k+b)/den,(m-b)*(k-b)/den],1)


def collect(texts,exact=False):
    rows={};sites=[[],[]]
    for i,s in enumerate(texts):
        row,_,_,options=one(s,exact)
        for kind,opt in enumerate(options): sites[kind].extend((i,p) for p in opt)
        for k,col in row.items(): rows.setdefault(k,[]).append(col)
    data={name:torch.tensor(vals,dtype=D) for name,vals in rows.items()}
    data['L1']=overlap(data['exposure']); data['laterL1']=overlap(data['sub'])
    return data,sites


def bootstrap(n,draws,seed):
    g=torch.Generator().manual_seed(seed)
    mat=torch.ones((draws+1,n),dtype=D)
    for j in range(1,draws+1):
        mat[j]=torch.bincount(torch.randint(n,(n,),generator=g),minlength=n)
    return mat


def results(data,w):
    # Keeping this linear in the number of poems avoids building resampled text.
    totals={k:w@v for k,v in data.items()}
    bins=totals['bins'].reshape(len(w),8,6)
    nf,ifirst,nl,il,ef,el=bins.unbind(-1)
    assert (nl>0).all()
    def std(y):return ((y/nl)*nf).sum(1)/nf.sum(1)
    first=ifirst.sum(1)/nf.sum(1); later=std(il)
    expected_first=ef.sum(1)/nf.sum(1); expected_later=std(el)
    rr=first/later; shuffle=expected_first/expected_later
    within,reverse,across,revacross=totals['pairs'].T
    tr=totals['trajectory'].reshape(len(w),4,3)
    drift=tr[:,:,2]/tr[:,:,0]
    out={'first':first,'later':later,'raw':rr,'null':shuffle,'adjusted':rr/shuffle,
         'open_size':first-later-expected_first+expected_later,
         'drift':drift[:,3]/drift[:,0],'drift_size':drift[:,3]-drift[:,0],
         'inside':within/(within+reverse),'across':across/(across+revacross)}
    out['order_size']=out['inside']-.5
    for j in range(4):
        out['P'+str(j+1)]=drift[:,j]
        out['I'+str(j+1)]=tr[:,j,1]/tr[:,j,0]
        if j:out['rise'+str(j)]=drift[:,j]-drift[:,j-1]
    for u in ('L1','laterL1'):
        n,npoem,obs,exp,mixed,eligible,yn,yy,wt,j01,j10=totals[u].T
        out[u]=obs/exp
        out[u+'_exposed']=yn/wt; out[u+'_other']=yy/wt
        out[u+'_rr']=yn/yy;out[u+'_or']=j01/j10
        out[u+'_diff']=(yn-yy)/wt
    for j,lab in ((1,'image'),(2,'person')):
        start,last,new=(totals['relation'][:,k+j]/totals['relation'][:,k] for k in (0,3,6))
        out[lab+'_reset']=(new-last)/(start-last)
        start,end=(totals['arc'][:,k+j]/totals['arc'][:,k] for k in (0,3))
        out[lab+'_first']=start;out[lab+'_final']=end;out[lab+'_change']=end-start
    if 'exact' in totals:
        nf,fi,nl,li=totals['exact'].reshape(len(w),80,4).unbind(-1)
        keep=nf*(nl>0)
        out['exactN']=keep.sum(1)
        out['exactF']=(fi*(nl>0)).sum(1)/out['exactN']
        out['exactL']=(keep*li/nl.clamp_min(1)).sum(1)/out['exactN']
        out['exactRR']=out['exactF']/out['exactL']
    return out


def interval(x,scale=1.):
    assert torch.isfinite(x).all()
    return (x[0].item()*scale,*(torch.quantile(x[1:]*scale,torch.tensor([.025,.975],dtype=D)).tolist()))


def report(key,x,scale=1.,decimals=5,printer=print):
    p,l,h=interval(x,scale)
    fmt=lambda v:f'{v:.{decimals}f}'
    printer(f'{key} {fmt(p)} [{fmt(l)}, {fmt(h)}]')
    return p,l,h


def bars(on,off):
    keep={s+'_kept':off[s+'_size']/on[s+'_size'] for s in ('open','drift','order')}
    lo=lambda x:interval(x)[1]
    out=[min(lo(on['raw']),lo(on['adjusted']))>=1.8,
         lo(on['drift'])>=1.4 and all(lo(on['rise'+str(j)])>0 for j in (1,2,3)),
         lo(on['inside'])>=.60 and interval(on['across'])[2]<.50,
         min(map(lo,keep.values()))>=2/3]
    return out,keep
