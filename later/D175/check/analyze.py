"""D175-v: independent replay. From here, use the campaign dpy analyze.py."""
import sys
sys.dont_write_bytecode=True
from copy import copy
from contextlib import redirect_stdout
from pathlib import Path
import json, re, math
import receipts as rec
sys.path.insert(0,str(rec.ROOT.parents[1]))
from tools.common import load
import torch

F=torch.float64
num='一兩三四'; ctrl='春秋冬夏風雨雪夢'; demonstrative='這那'
X='個朵盞滴輪片句杯雙'; OTHER='沒新喊蝶訴然走醉終'; Y='人花燈淚月葉話酒手'
T='月人年時歲日天夜'; U='花君兒歌字青衣梨'; w=X.index('輪'); rest=[i for i in range(len(X)) if i!=w]
counts={}

def ck(a,b,tol=1e-10):
    err=(a-b).abs().max().item(); assert err<tol, err; return err

def agree(ln,values,show=True):
    # Compare in order, at the published precision, *after* independent calculation.
    ours=[format(float(x),'+.6f') for x in values]
    theirs=re.findall(r'[+-]\d+\.\d{6}(?!\d)',rec.row(ln))
    assert ours==theirs,(ln,ours,theirs)
    counts[ln]=len(ours)
    if show: print('MATCH',ln,rec.row(ln))

def generate(m,folder,start):
    entries=[json.loads(l) for l in (folder/'leads.jsonl').read_text().splitlines()]
    assert len(entries)==160
    pages=[]
    for i,e in enumerate(entries):
        n=8+4*(i%4); page=m.generate('~',n,.85,seed=start+i)
        assert e=={'seed':start+i,'lead':page} and '＊' not in page and len(page)==n+1
        pages.append(page)
    print(folder.name,'regenerated exact leads',len(pages),'unique',len(set(pages)),'seeds',start,'to',start+len(pages)-1)
    return pages

def ix(s):
    ids=[model.id[c] for c in s];assert 1 not in ids
    return ids

def descriptors():
    global cards,off,active,han,untagged,alt,dose,mo,vec59
    cards=model.W['descriptors']; active=cards[:96]>.3
    off=torch.tensor([float(r[r<=.3].mean()) for r in cards[:96]],dtype=F)
    for r in [39,58,59]:
        chars=model.decode(torch.where(active[r])[0].tolist());print('row',r,chars,'off',format(float(off[r]),'+.10f'))
        if r!=39: assert chars in rec.row(r-46) and f'{off[r]:+.10f}' in rec.row(r-46)
    assert active[58,ix(num)].all() and not active[58,ix(ctrl+demonstrative)].any()
    assert active[59,ix(T)].all() and not active[58:60,ix(U+OTHER)].any()
    assert set(c for c in Y if active[59,ix(c)[0]])==set('人月')
    assert Y[w]=='月' and not set(T)&set(U)
    assert torch.equal(model.W['bias'][0].expand_as(model.W['bias']),model.W['bias'])
    freq=(model.W['bias'][0].softmax(0)*57714).round().long()-1
    assert freq.sum()==57330
    size=active.sum(0); length=torch.linalg.vector_norm(model.unembed,dim=1)
    assert torch.equal(size[ix(X)],size[ix(OTHER)])
    print('Bridge controls (count / active tags):',[(x,int(freq[a]),int(size[a]),b,int(freq[c]),int(size[c])) for x,a,b,c in zip(X,ix(X),OTHER,ix(OTHER))])
    han=[j for j,c in enumerate(model.vocab) if '\u3400'<=c<='\u9fff']
    untagged=[j for j in han if not active[58:60,j].any()]
    pool=[j for j in untagged if model.vocab[j] not in set(X+Y+OTHER+num+ctrl+demonstrative+T+U)]
    def dist(y,j): return math.log((1+int(freq[y]))/(1+int(freq[j])))**2+(int(size[y]-size[j])/2)**2+math.log(float(length[y]/length[j]))**2
    alt=[min(pool,key=lambda j:(dist(y,j),j)) for y in ix(T)]
    for i,trio in enumerate(zip(ix(T),ix(U),alt)):
        desc=' '.join(f'{model.vocab[j]}:{freq[j]}:{size[j]}:{length[j]:.4f}' for j in trio)
        assert desc==rec.row(16+i);print('MATCH foil',desc)
    print('Han, unmarked, pool, alternate',len(han),len(untagged),len(pool),model.decode(alt))
    assert model.decode(alt) in rec.row(24)
    dose=cards[59,ix(T)]-off[59]; agree(14,dose)
    mo=ix('月')[0];vec59=model.W['output.meaning'][:,59]

# Exact next-step swap by key. Each term is a within-counter log odds;
# use the direct definition (not the source's signed-term decomposition).
def swaps(p):
    return torch.stack([(p[...,w,mo]-p[...,w,ix(Y)[r]])-(p[...,r,mo]-p[...,r,ix(Y)[r]]) for r in rest],-1)

def gap(p):
    v=p[...,ix(Y)];correct=torch.eye(9,dtype=torch.bool)
    return v[...,correct].mean(-1)-v[...,~correct].mean(-1)

def wheelminus(p): return (p[...,w:w+1,:]-p[...,rest,:]).mean(-2)
def select(p):
    pairs=p[...,mo,None]-p[...,ix(T[1:])]
    return wheelminus(pairs).mean(-1)

def planted():
    base=torch.arange(9,dtype=F)[:,None]+torch.linspace(-1,1,384,dtype=F)[None,:]
    assert abs(gap(base))<1e-12 and swaps(base).abs().max()<1e-12
    for ln,shared,local,unique in [(7,1,0,0),(8,0,1,0),(9,0,0,1)]:
        delta=torch.zeros_like(base); delta[:,ix(T)]=shared;delta[w,ix(T)]+=local
        intact=base+delta; intact[w,mo]+=unique
        cut=intact.clone(); cut[:,mo]-=delta[:,mo]
        s=swaps(intact).mean(); h=s-swaps(cut).mean()
        # Compute actual paired odds, not just the signal planted in the targets.
        j=((intact-base)[rest][:,ix(T)]-(intact-base)[rest][:,ix(U)]).mean()
        vals=[j,s,h,select(intact)];agree(ln,[0. if abs(t)<1e-12 else t for t in vals])
    print('Nuisance row and column shifts cancel. Local59: intact 人 cancels one exchange; muting 月 alone leaves 人 intact.')

# In the independent estimator, route only the inserted starter via the unused ＊ input.
# Stock Daughter.forward performs every transformer step, with the pointer hard-masked.
def read(ids,sh):
    final=[]
    def scores(x,name,i):
        if name=='pointer':
            final.append(x[:,-1].clone())
            return x.new_full((len(x),x.size(1),x.size(1)),-torch.inf)
        return model._scores(x,name,i)
    sh._scores=scores
    logp=sh.forward(ids)[:,-1].clone()/.85
    logp[:,1]=-torch.inf
    return final[0],logp.log_softmax(-1)

def state_and_lp(pages,starters,bridges,edit,skip=False):
    for s in starters:
        sh=copy(model); sh.embed=model.embed.clone()
        if skip: sh.c=dict(sh.c,layers=0)
        if edit:
            j=ix(s)[0]; target=off[58] if edit=='off' else cards[58,ix(num)].mean()
            sh.embed[1]=model.embed[j]+model.W['input.meaning'][:,58]*(target-cards[58,j])
        z=torch.empty((len(pages),9,128),dtype=F); logs=torch.empty((len(pages),9,384),dtype=F)
        for start in range(4):
            places=list(range(start,len(pages),4))
            for block in range(0,len(places),8):
                which=places[block:block+8]
                ids=torch.tensor([ix(pages[k]+s+x) for k in which for x in bridges])
                if edit: ids[:,-2]=1
                state,p=read(ids,sh)
                z[which]=state.reshape(-1,9,128);logs[which]=p.reshape(-1,9,384)
        yield z,logs

def panel(pages,starters,edit=None,bridges=X,skip=False):
    ds=[]
    for z,lp in state_and_lp(pages,starters,bridges,edit,skip):
        q=(z@model.unembed.T+model.W['bias'][0])/.85
        q[...,1]=-torch.inf
        ck(q.softmax(-1),lp.exp())
        # Re-score subtracting the output contribution analytically. Re-normalize each
        # alternative's odds against its foil. Also remove only 月 for the actual swap.
        removed=(z@vec59).unsqueeze(-1)*dose/.85
        full=q.clone();full[...,ix(T)]-=removed
        logall=full.log_softmax(-1)
        mcut=q.clone();mcut[...,mo]=full[...,mo];mcut=mcut.log_softmax(-1)
        for a in (lp,q,mcut,logall): a[...,1]=0
        ds.append(dict(lp=lp,q=q,cut=mcut,allcut=logall,prob=lp[...,mo].exp(),prob0=mcut[...,mo].exp(),z=z))
    return ds

def avg(ds): return {k:torch.stack([d[k] for d in ds]).mean(0) for k in ds[0]}
def diff(a,b): return {k:a[k]-b[k] for k in a}

def components(d):
    a=d['lp']; p=d['allcut']; j=a[...,ix(T)]-a[...,ix(U)]
    i=j-(p[...,ix(T)]-p[...,ix(U)])
    ck(i,(d['z']@vec59)[...,None]*dose/.85)
    S=swaps(a).mean(-1); So=swaps(d['cut']).mean(-1); H=S-So
    ck(S,swaps(d['q']).mean(-1));ck(H,wheelminus(i)[:,0])
    return torch.stack([gap(a),S,So,H,j[:,rest].mean((1,2)),i[:,rest].mean((1,2)),j[:,w].mean(-1),i[:,w].mean(-1),select(a),select(p),d['prob'][:,w],a[:,w,mo]],-1),j,i

def summary(line,d):
    a=components(d)[0];agree(line,a.mean(0));return a

def factorial(a,line):
    for shift in range(2):
        p=a[['lp','cut'][shift]]; pr=a[['prob','prob0'][shift]]
        v=[]
        for x in [p[...,mo]-p[...,ix('花')[0]],pr,p[...,mo]]: v.extend((x[:,w].mean(),x[:,rest].mean()))
        agree(line+shift,[*v,swaps(p).mean(),gap(p).mean(),select(p).mean()])

def resampling():
    global bs
    # Same random stream; use a matrix of multiplicities to obtain all resampled means.
    g=torch.Generator().manual_seed(17527)
    ids=4*torch.randint(40,(3000,160),generator=g)+torch.arange(160)%4
    bs=torch.zeros((3000,160),dtype=F).scatter_add_(1,ids,torch.ones_like(ids,dtype=F))
    assert (bs.view(3000,40,4).sum(1)==40).all()
    bs/=160
    print('Paired bootstrap: 3000 draws, 40 of each length, seed 17527, 95% percentile by whole opening.')

def ci(line,v,den=None,show=True):
    draws=bs@v;mid=v.mean()
    if den is not None:
        assert abs(bs@den).min()>.05;draws/=bs@den;mid/=den.mean()
    low,high=torch.quantile(draws,torch.tensor([.025,.975],dtype=F))
    agree(line,[mid,low,high],show)
    return float(low),float(high)

# Separate numerical replay of the worker's 360 reference checks. Preserve the worker's
# projection and batching sizes specifically here, for the last digits of the maximum.
def spots(families):
    edited={}
    for mode,letters,value in [('off',num,off[58]),('add',ctrl,cards[58,ix(num)].mean())]:
        jj=ix(letters); dd=cards[:,jj].clone();dd[58]=value
        edited[mode]=(model.W['input.word'][:,jj]+model.W['input.meaning']@dd).T[0]
    tables=[model.unembed]
    for j in ix(T):
        u=model.unembed.clone(); d=cards[:,[j]].clone(); d[59]=off[59]
        u[j]=(model.W['output.word'][:,[j]]+model.W['output.meaning']@d).flatten();tables.append(u)
        ck(u[j],model.unembed[j]-vec59*(cards[59,j]-off[59]))
    errors=[]
    for pages,ss,bridges,edit in families:
        for st in range(4):
            x=torch.tensor([ix(p+s+b) for p in pages[st::4] for s in ss for b in bridges][:96])
            sh=copy(model); single=x[:1].clone()
            if edit:
                sh.embed=sh.embed.clone();sh.embed[1]=edited[edit];x[0,-2]=1
                alias=next(a for a in han if a not in single[0].tolist())
                sh.embed[alias]=edited[edit];single[0,-2]=alias
            z,_=read(x,sh);del sh._scores
            for out in tables:
                sh.unembed=out
                cache={}; p=sh.forward(single,cache)[:,-1].exp()
                v=p.scatter_add(1,single,-cache['copy'][:,-1]); assert v.min()>0
                by_cache=v.log()/.85
                by_state=(z[:1]@out.T+model.W['bias'][0])/.85
                by_cache[:,1]=by_state[:,1]=-torch.inf
                errors.append(ck(by_cache.softmax(1),by_state.softmax(1),1e-9))
    print('Stock minus copy: checks',len(errors),'max',format(max(errors),'.6g'),'source:',rec.row(272))
    assert len(errors)==360 and f'{max(errors):.6g}' in rec.row(272)

def directions(d):
    meanstate=d['z'].mean(0)
    away=meanstate[rest].mean(0)
    dirs=model.W['output.meaning'].T[:96]
    score=(dirs@torch.stack([away,meanstate[w]-away]).T)/.85
    for c in [mo]+ix(U):
        tags=torch.where(active[:,c])[0];real=(cards[tags,c]-off[tags])[:,None]*score[tags]
        agree(235+([mo]+ix(U)).index(c),real.flatten(),False)
    rr=[r for r in range(96) if r not in [58,59] and active[r,han].any()]
    eq=score*vec59.norm()*dose[0]/dirs.norm(dim=1)[:,None]
    for j in range(2):
        vals=eq[rr,j];above=(vals<eq[59,j]).sum().item()
        assert f'{above}/{len(rr)}' in rec.row(232+j)
        agree(232+j,[eq[59,j],vals.min(),vals.median(),vals.max()])

@torch.inference_mode()
def main():
    global model
    ss=rec.check(); print('Verifier scripts:',rec.digest(Path('analyze.py')),rec.digest(Path('receipts.py')))
    model=load(threads=1)
    assert torch.get_num_threads()==1 and model.embed.dtype==F and model.embed.device.type=='cpu'
    print('Stock CPU float64, threads=1. Conditional scoring T=0.85. No pointer; id 1 blocked.')
    tables=[model.embed,model.unembed,*model.W.values()];saved=[a.clone() for a in tables]
    descriptors(); planted()
    prior=generate(model,rec.D,106270001)
    d=diff(avg(panel(prior,num)),avg(panel(prior,num,'off')))
    old=[gap(d['lp']).mean(),swaps(d['lp']).mean()]
    agree(25,[old[0],old[0],old[1],old[1]])
    assert all(abs(float(a)-b)<.000002 for a,b in zip(old,[.014056,.603443]));del d
    pages=generate(model,rec.A,175270001)
    clean=[i for i,p in enumerate(pages) if p not in prior and set('月輪人').isdisjoint(p)]
    assert len(set(pages))==160 and not set(prior)&set(pages) and len(clean)==125
    print('Overlap',len(set(prior)&set(pages)),'clean',len(clean))
    poem=model.generate('~',80,.85,seed=20261227)
    assert poem.encode()==(rec.A/'poem.txt').read_bytes();print('Stock poem exact 20261227 n=80',rec.sha(poem.encode()))
    # Directly verify no-layer null using stock with layer count set to zero in memory.
    tiny=pages[:4]; bare=avg(panel(tiny,num,skip=True));mute=avg(panel(tiny,num,'off',skip=True))
    assert ck(bare['lp'],mute['lp'])==0; print('No-layer maximum log probability shift 0');summary(38,bare)
    resampling()
    plus=panel(pages,num);minus=panel(pages,num,'off')
    on=avg(plus);offn=avg(minus);d=diff(on,offn)
    allvals,j,i=components(d); agree(39,allvals.mean(0)); g,s,s0,h,ja,ia,jw,iw,p,p0,dp,dl=allvals.T
    for k in range(4):
        summary(54+k,diff(plus[k],minus[k]));agree(59+k,allvals[k::4].mean(0))
    summary(58,diff(avg(plus[1:]),avg(minus[1:])));agree(63,allvals[clean].mean(0));del plus,minus
    cn=avg(panel(pages,ctrl));trans=avg(panel(pages,ctrl,'add'))
    dem=avg(panel(pages,demonstrative));none=avg(panel(pages,['']))
    for row,a in enumerate([on,offn,cn,trans,dem,none],32): summary(row,a)
    for line,b,c in [(40,on,cn),(46,on,dem),(47,on,none),(48,trans,cn)]:
        metrics=summary(line,diff(b,c))
        if line in [40,48]:
            for ln,col in enumerate([1,3,4,5,8],line+1):ci(ln,metrics[:,col],show=False)
    for a,line in [(on,67),(offn,69),(cn,73),(trans,71)]:factorial(a,line)
    for b in range(9):
        odds=[(a[key][:,b,mo]-a[key][:,b,ix('花')[0]]).mean() for key in ['lp','cut'] for a in [on,offn]]
        agree(76+b,[*odds,odds[0]-odds[1],odds[2]-odds[3],i[:,b,0].mean(),*((a['lp'][:,b,mo]-a['lp'][:,b,ix('花')[0]]).mean() for a in [cn,trans])],False)
    # Signed components from individual rival/bridge scores, independently of swaps().
    for line,key in [(105,'lp'),(124,'q')]:
        a=d[key];terms=[]
        for u,r in enumerate(rest):
            v=ix(Y)[r]; piece=torch.stack((a[:,w,mo],-a[:,w,v],-a[:,r,mo],a[:,r,v]),-1)
            ck(piece.sum(-1),swaps(a)[:,u]);terms.append(piece)
            if key=='lp':agree(89+u,[*piece.mean(0),swaps(on['lp'])[:,u].mean(),swaps(a)[:,u].mean(),swaps(d['cut'])[:,u].mean(),(i[:,w,0]-i[:,r,0]).mean()],False)
        one,two,three,four=torch.stack(terms).mean(0).T
        for step,t in enumerate([one,two,three,four,two+three+four,one+two,three+four,one+three,two+four]):
            ci(line+2*step,t);ci(line+2*step+1,t,s,show=(step in [0,5,6]))
    nwin=int((swaps(d['lp']).mean(0)>0).sum());print('Positive exchanges',f'{nwin}/8');assert f'{nwin}/8' in rec.row(97)
    ci(98,g);slow=ci(99,s)[0];ci(100,s0);hlo=ci(101,h)[0];ci(102,h,s);half=ci(103,h-s/2)
    ci(142,dp);ci(143,d['prob0'][:,w]);ci(144,d['prob'][:,rest].mean(1))
    for b in range(9):
        agree(146+b,[v[:,b].mean() for v in [on['prob'],offn['prob'],d['prob'],d['lp'][...,mo],d['q'][...,mo],j[...,0],i[...,0]]],False)
        agree(156+b,d['lp'][:,b,ix(Y)].mean(0),False)
    non=diff(avg(panel(pages,num,bridges=OTHER)),avg(panel(pages,num,'off',OTHER)))
    _,jn,inn=components(non);a=d['lp'];jalt=a[...,ix(T)]-a[...,alt]
    for b in range(9):
        agree(169+b,[*j[:,b].mean(0),*[t[:,b].mean() for t in (j,i,j-i,jalt,jn,inn)]],False)
    R=wheelminus(a); M=R[:,mo]; Z=R[:,ix(T[1:])].mean(-1); V=R[:,ix(U)].mean(-1)
    for b,(x,y) in enumerate(zip(ix(T),ix(U))):
        t=torch.stack((j[...,b],i[...,b],(j-i)[...,b],jalt[...,b],a[...,x],a[...,y]),-1)
        agree(179+b,[*t[:,rest].mean((0,1)),*t[:,w].mean(0),R[:,x].mean(),R[:,y].mean()],False)
    for line,c in enumerate(torch.where(active[59])[0].tolist(),188):
        z=(d['z']@vec59)*(cards[59,c]-off[59])/.85
        agree(line,[a[:,rest,c].mean(),a[:,w,c].mean(),R[:,c].mean(),z[:,rest].mean(),z[:,w].mean()],False)
    goodc=int((j[:,rest].mean((0,2))>0).sum());goodt=int((j[:,rest].mean((0,1))>0).sum())
    assert f'counters={goodc}/8 targets={goodt}/8' in rec.row(211);print(rec.row(211))
    jlo=ci(212,ja)[0];ilo=ci(213,ia)[0]; altj=jalt[:,rest].mean((1,2))
    for ln,v in enumerate([ja-ia,altj,a[:,rest][:,:,ix(T)].mean((1,2))-a[:,rest][:,:,untagged].mean((1,2)),j[:,rest,0].mean(1),i[:,rest,0].mean(1),jw,iw,j[:,w,0],i[:,w,0],jw-ja,iw-ia,j.mean((1,2)),i.mean((1,2)),jn.mean((1,2)),inn.mean((1,2)),ja-jn[:,rest].mean((1,2)),ia-inn[:,rest].mean((1,2))],214): ci(ln,v)
    directions(d)
    for ln,v in enumerate([M,Z,V,M-V,M-R[:,alt].mean(1),M-R[:,untagged].mean(1),M-R[:,ix(U)[0]]],247):ci(ln,v)
    plo=ci(254,p)[0];p0lo=ci(255,p0)[0];ci(256,p-p0);ci(257,s-p);ci(258,p,s)
    agree(259,R[:,ix(T)].mean(0));vs=M[:,None]-R[:,ix(T[1:])];agree(260,vs.mean(0))
    beats=int((vs.mean(0)>0).sum());rank=sorted(han,key=lambda c:-float(R[:,c].mean()))
    top=' '.join(f'{model.vocab[c]}:{R[:,c].mean():+.6f}' for c in rank[:12]);pos=rank.index(mo)+1
    assert f'{beats}/7' in rec.row(261) and f'{pos}/{len(han)}' in rec.row(261) and top in rec.row(261)
    print('MATCH',rec.row(261))
    f0,f1=[(d[k][...,mo]-d[k][...,ix(T[1:])].mean(2)).mean(0) for k in ('lp','allcut')]
    for b in range(9): agree(263+b,[f0[b],f1[b],f0[w]-f0[b],f1[w]-f1[b]])
    assert f0[w]>0 and (f0[rest]<0).all()
    rep=slow>.30 and nwin>=6 and abs(g.mean().item())<.10
    unit=jlo>.10 and ilo>.10 and goodc>=6 and goodt>=6 and float(altj.mean())>0
    majority='yes' if rep and hlo>.15 and half[0]>0 else 'no' if rep and half[1]<0 else 'unresolved'
    specific=rep and plo>.15 and p0lo>.15 and beats>=6
    print('Replication, shared boost, majority, residual:',rep,unit,majority,specific)
    assert (rep,unit,majority,specific)==(True,False,'no',True)
    # Added diagnostic: detectable contrasts for histories only, not an estimate for new words.
    print('Post-hoc precision diagnostic: normal-approximation 80% detectable shift for a single two-sided 5% test about a fixed boundary (2.802 SE); no power claim for the composite decision or other vocabularies.')
    for name,v in [('S',s),('gap',g),('H',h),('H-S/2',h-s/2),('j',ja),('i',ia),('P',p),('Poff',p0),('direct probability',dp)]:
        se=(v.reshape(-1,4).var(0).sum()/(4**2*40)).sqrt().item()
        print(name,'stratified SE',f'{se:.7f}','detectable shift',f'{2.802*se:.7f}')
    spots([(prior,num,X,None),(prior,num,X,'off'),(pages,num,X,None),(pages,num,X,'off'),(pages,ctrl,X,None),(pages,ctrl,X,'add'),(pages,demonstrative,X,None),(pages,[''],X,None),(pages,num,OTHER,None),(pages,num,OTHER,'off')])
    print('Ordered signed six-decimal comparisons:',sum(counts.values()),'in',len(counts),'distinct source lines. Mismatches 0.')
    assert all(torch.equal(a,b) for a,b in zip(tables,saved)) and rec.snapshot()==ss and rec.digest(rec.MODEL)==rec.PIN and rec.digest(Path('PREREG.md'))==rec.REG
    print('All',len(ss),'source files unchanged. In-memory stock tables unchanged. PREREG pin held.')
    print('Weights end sha256',rec.digest(rec.MODEL))
    print('D175-v complete; all computational checks passed.')

if __name__=='__main__':
    with open('output.txt','w',encoding='utf8',buffering=1) as dst, redirect_stdout(dst): main()
    print('D175-v complete: see output.txt')
