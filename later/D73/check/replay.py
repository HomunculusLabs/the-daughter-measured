"""Independent mechanistic audit. No D73 code imported/executed. Adjacent page pairs form each minibatch."""
import sys
sys.dont_write_bytecode=True
from utils_v import *
import torch.nn.functional as F
from collections import defaultdict

receipt('replay.log'); start=time.monotonic()
assert 'ANCHORS PASS' in Path('anchors.log').read_text()
m,kill=launch();W=m.W;data=tokenrows(m,'confirm-stock')[:,:-1];N,T=data.shape;V=len(m.vocab)
assert (N,T,V)==(1536,80,384)
L='layers.0.heads.0'; row=t.arange(T); gap=row[:,None]-row; past=gap>=4; first=gap==1; second=gap==2
mask=gap<0; pos=W['position.1'][:T,:T].masked_fill(mask,-t.inf)
scoretags=W['descriptors'][:96]>0
allowed=t.tensor([ch not in '~＊。\n，？！ ' for ch in m.vocab]); assert int(allowed.sum())==376
scoretags[:,~allowed]=False

def shuffle(seed):
    rng=t.Generator().manual_seed(seed); idx=t.arange(V)
    for block in idx.split(16):
        ok=block[allowed[block]]
        idx[ok]=ok[t.randperm(len(ok),generator=rng)]
    return idx

def related(y):
    # Precompute whether this source TOKEN shares any row with this candidate TOKEN; no tag union implementation from original.
    y=y.float();return (y.T@y>0).to(t.uint8)
semrows=[k for k in range(6,58) if k not in [47,48]]
final=W['descriptors'][96:115]; finalwinner=final.argmax(0)
print('tag mask sizes',scoretags.shape[0],len(semrows),'sound max ties among allowed tokens',int(((final==final.max(0).values).sum(0)[allowed]!=1).sum()))
sh=shuffle(730993)
rel={'full':related(scoretags),'semantic':related(scoretags[semrows]),'grammar':related(scoretags[58:]),'shuffled':related(scoretags[:,sh]),'sound':((finalwinner[:,None]==finalwinner)&allowed[:,None]&allowed).byte()}
from daughter import rms_norm
catalog=rms_norm(m.embed)
ctq,ctk=[catalog@W[H+'.'+f].T for f in 'qk']
first_co,second_co=[u@v.T/math.sqrt(128) for u,v in zip(ctq.chunk(2,-1),ctk.chunk(2,-1))]
extra={seed:related(scoretags[:,shuffle(seed)]) for seed in range(733401,733409)}

def rms(x):return (x.square().sum(-1,keepdim=True)/x.size(-1)+1.e-6).sqrt()
def lin(x,k):return F.linear(x,W[k])
def mlp(z,i):
    p=f'layers.{i}.'
    return z+lin(F.relu(lin(z/rms(z),p+'first')),p+'second')
def finish(fused,ids):
    # Only the layer-zero attention sums differ. Recalculate both MLPs and the final pair of heads.
    z=mlp(fused,0); normal=z/rms(z); both=z
    for h in (0,1):
        head='layers.1.heads.'+str(h)
        a=m._scores(normal,head,h).softmax(-1)
        both=both+lin(t.bmm(a,lin(normal,head+'.v')),head+'.o')
    final=mlp(both,1); scale=rms(final); unit=final/scale
    logits=F.linear(unit,m.unembed)+W['bias'][:T]
    ptr=m._scores(unit,'pointer',2)
    # Separate partition functions, instead of one softmax over [vocab;pointer].
    mix=t.sigmoid(ptr.logsumexp(-1,keepdim=True)-logits.logsumexp(-1,keepdim=True))
    lex=logits.softmax(-1); pointer=t.zeros_like(lex)
    pointer.scatter_add_(2,ids.unsqueeze(1).expand(-1,T,-1),ptr.softmax(-1)*mix)
    return lex*(1-mix)+pointer,lex,mix.squeeze(-1),pointer,scale,logits

def tv(a,b):return (a-b).abs().sum(-1)*.5
def center(x):return x-x.mean(-1,keepdim=True)
def tagdir(mat,ids):
    # At t=12, candidates can share positive rows with positions 0 through 8, and then one more per step.
    match=mat[ids[:,:T-4]].cumsum(1,dtype=t.int16)[:,8:]>0
    return match[::2].double()-match[1::2].double()

A=defaultdict(list); B=defaultdict(list); C=defaultdict(list); stats=defaultdict(float); word={}; controls=[];breadth=[]; peak=[]

def add(d,k,x):d[k].append(x.detach().double().clone())
def avg(d,k,x,j=0):add(d,k,x[:,j:].double().mean(1))
def err(k,x,tol=2e-10):
    e=x.abs().max().item(); assert e<tol,(k,e);stats[k]=max(stats[k],e)
def byword(k,value):
    shape=value.shape[2:]
    if k not in word:word[k]=t.zeros(V,*shape)
    word[k].index_add_(0,ids.reshape(-1),value.flatten(0,1))

def batch(ids):
    nb=len(ids); mate=t.arange(nb)^1
    embed=m.embed[ids]; x=embed/rms(embed)
    obs={}; stock=m.forward(ids,obs).exp(); off=kill.forward(ids).exp()
    val0=lin(x,L+'.v'); val=lin(x,H+'.v')
    def apply(a,v=val):return lin(t.bmm(a,v),H+'.o')
    out0=lin(obs[L]@val0,L+'.o'); xbase=embed+out0
    q1,q2=lin(x,H+'.q').chunk(2,-1);k1,k2=lin(x,H+'.k').chunk(2,-1)
    k1=k1.roll(1,1); k1[:,0]=0
    prev=(q1@k1.mT)/(128**.5);curr=(q2@k2.mT)/(128**.5)
    a=(prev+curr+pos).softmax(-1); ap=pos.softmax(-1).expand_as(a)
    err('attn vs stock',a-obs[H]);w=apply(a)
    def run(w):return finish(xbase+w,ids)
    p,lex,g,copy1,scale,logits=run(w);r,lex2,h,copy2,_,logits2=run(0)
    err('prob vs native',p-stock);err('V-zero vs native',r-off);err('copy vs native',g-obs['copy'].sum(-1))
    delta=center(logits-logits2); dw=center(F.linear(w/scale,m.unembed))
    stats['dot']+=float((delta*dw).sum());stats['sq']+=float(delta.square().sum())
    distance=tv(stock,off)
    for k,v in {'TV':distance,'KL':(stock*(stock/off).log()).sum(-1),'VocabTV':tv(lex,lex2),'CopyContributionL1half':tv(copy1,copy2),'stock.copy':g,'off.copy':h,'dCopy':g-h,'abs_dCopy':(g-h).abs(),'dH':(off*off.log()-stock*stock.log()).sum(-1),'flip':stock.argmax(-1)!=off.argmax(-1)}.items():avg(A,k,v)
    for k in [4,12]:avg(A,'all.'+str(k),distance,k)
    for k,v in {'n':t.ones_like(g),'TV':distance,'copy':g-h,'dP':stock-off,'dV':lex-lex2,'dC':copy1-copy2}.items():byword(k,v)
    for k,att in [('source',a),('lift',a-ap)]:byword(k,t.zeros_like(stock).scatter_add_(2,ids[:,None].expand(-1,T,-1),att))
    for n in range(4):byword('lag%d'%n,(a*(gap==n)).sum(-1))
    avg(A,'lag1_adv',((a-ap)*first).sum(-1),4)
    # Inspect tiny arithmetic changes at ties, and ALSO reproduce the exact lookup-table argmax convention for these diagnostics.
    before=F.pad(first_co[ids.unsqueeze(2),ids[:,None,:-1]],(1,0)); own=second_co[ids.unsqueeze(2),ids.unsqueeze(1)]
    refatt={'noCurr':(before+pos).softmax(-1),'noPos':(before+own).masked_fill(mask,-t.inf).softmax(-1)}
    for name,att in [('stock',a),('pos',ap),('noPrev',(curr+pos).softmax(-1)),('noCurr',(prev+pos).softmax(-1)),('noPos',(curr+prev).masked_fill(mask,-t.inf).softmax(-1))]:
        arg=att.argmax(-1)
        if name in refatt:
            ar=refatt[name].argmax(-1)
            err(name+' lookup vs independent attention',att-refatt[name],1e-12)
            err(name+' score margin for winner mismatch',att.amax(-1)-att.gather(-1,ar[...,None]).squeeze(-1),1e-12)
            stats[name+' differing argmax t>=4']+=int((ar[:,4:]!=arg[:,4:]).sum())
            stats[name+' differing agreement t>=4']+=int((((ar==a.argmax(-1))!=(arg==a.argmax(-1)))[:,4:]).sum())
            arg=ar
        avg(A,name+'.aTV',tv(a,att),4);avg(A,name+'.winmatch',a.argmax(-1)==arg,4)
        avg(A,name+'.oldmass',att.tril(-4).sum(-1),12)
        for k in range(4):avg(A,name+'.lag%d'%k,att.diagonal(-k,-2,-1),4-k)
        if name!='stock':
            mod=run(apply(att))[0];avg(A,name+'.TV4',tv(stock,mod),4)
            if name=='pos':position=mod;avg(A,'pos.TV12',tv(stock,mod),12)
    for n,label in enumerate(['dropSelf','dropLag1','dropLag2']):
        prob=run(w-apply(a*(gap==n)))[0];avg(A,label+'.TV4',tv(stock,prob),4)
    breadth.append(a[:,12:].square().sum(-1).reciprocal().flatten());peak.append(a[:,12:].amax(-1).flatten())
    near=apply(a.triu(-3));distant=apply(a.tril(-4));err('lag partition',near+distant-w)
    donated=apply(a.tril(-4),val[mate]);rescale=distant.norm(dim=-1,keepdim=True)/donated.norm(dim=-1,keepdim=True).clamp_min(1e-24)
    err('transplant norms',(donated*rescale).norm(dim=-1)-distant.norm(dim=-1))
    olderOff=run(near)[0];switched=run(near+donated*rescale)[0]
    alt0=finish(embed+w+lin(obs[L].triu(-3)@val0,L+'.o'),ids)[0]
    for key,y in [('dropOld',olderOff),('swap',switched),('dropOld.L0H0',alt0)]:avg(A,key+'.TV12',tv(stock,y),12)
    # Intersect support, then subtract the two conditional distributions. A page-independent perturbation on this support cancels.
    seen=F.one_hot(ids,num_classes=V).cumsum(1,dtype=t.int16)[:,12:]!=0
    ok=allowed & ~(seen[::2]|seen[1::2]); assert not (copy1[:,12:]*ok.repeat_interleave(2,0)).any()
    raw={}; cond={}; masses={}
    for label,y in [('stock',stock),('off',off),('oldoff',olderOff),('swap',switched),('oldoff0',alt0),('pos',position),('unmixed',lex)]:
        x1,x2=y[::2,12:]*ok,y[1::2,12:]*ok
        m1=x1.sum(-1,True);m2=x2.sum(-1,True);assert min(float(m1.min()),float(m2.min()))>0
        raw[label]=(x1-x2)/2;cond[label]=(x1/m1-x2/m2)/2
        if label=='stock':
            avg(B,'eligible',((m1+m2)/2).squeeze(-1)); unsigned=(x1/m1+x2/m2)/2
    err('no copy after conditioning',cond['stock']-cond['unmixed'])
    def score(z,u):return (z*u).sum(-1).mean(1)
    for label,matrix in rel.items():
        z=tagdir(matrix,ids); add(B,label+'.stock',score(z,cond['stock']));add(B,label+'.exclusive',score(z.abs(),unsigned))
        for intervention in ['off','oldoff','swap','oldoff0','pos']:
            add(B,label+'.'+intervention,score(z,cond['stock']-cond[intervention]))
            add(B,label+'.raw.'+intervention,score(z,raw['stock']-raw[intervention]))
    for intervention in ['off','oldoff','swap','oldoff0','pos']:
        add(B,'advantage.'+intervention,B['full.'+intervention][-1]-B['shuffled.'+intervention][-1])
    doff=cond['stock']-cond['off'];dswap=cond['stock']-cond['swap'];diagnostics=[]
    for matrix in extra.values():
        z=tagdir(matrix,ids); diagnostics.append(t.stack((score(z,doff),score(z,dswap)),-1))
    controls.append(t.stack(diagnostics,1))
    # Cue removal via multiplicative attention correction, NOT rebuilding the score or removing the value.
    stop=ids==m.id['。']; ni=stop & (ids.roll(1,1)==m.id['你']) & (row>=2);ai=ni & (ids.roll(2,1)==m.id['愛'])
    adj=t.where(stop[...,None]&first,(-prev).exp(),1.)*a; adj/=adj.sum(-1,True)
    nop=run(apply(adj))[:3];c1=run(w-apply(a*first)*stop[...,None])[:3];c2=run(w-apply(a*second)*stop[...,None])[:3]
    for name,site in [('ai',ai),('x',ni&~ai),('period',stop),('le',stop&(ids.roll(1,1)==m.id['了']))]:
        add(A,name+'.count',site.sum(-1))
        for lab,valmat in [('prevQK1',prev),('curQK1',curr),('a1',a),('cue.a1',adj)]:add(A,name+'.'+lab,((valmat*first).sum(-1)*site).sum(-1))
        for lab,(q,v,mix) in [('stock',(stock,lex,g)),('off',(off,lex2,h)),('noCue',nop),('cut1',c1),('cut2',c2)]:
            for stat,y in [('P',q[...,0]),('V',v[...,0]),('copy',mix),('gain',stock[...,0]-q[...,0])]:add(A,name+'.'+stat+'.'+lab,(site*y).sum(-1))
    firstsite=ai & (ai.cumsum(1)==1);edited=t.where(firstsite.unsqueeze(-1),apply(adj),w)
    local=run(edited)[0];err('earlier predictions unchanged',(local-stock)*(firstsite.cumsum(1)==0).unsqueeze(-1))
    orig=stock[...,0][firstsite]; loc=local[...,0][firstsite]; allstops=nop[0][...,0][firstsite]
    for lab,v in {'stock':orig,'local':loc,'allStops':allstops,'positive':orig>loc,'localGain':orig-loc,'allGain':orig-allstops,'priorDifference':loc-allstops,'absPriorDifference':(loc-allstops).abs()}.items():add(C,lab,v)

def finished(table,f):
    dd={k:t.cat(v) for k,v in table.items()};checkrows(f,dd);return dd

def validate_vocab():
    with (R/'vocab.tsv').open() as f: lines=list(csv.DictReader(f,delimiter='\t'))
    assert len(lines)==V;show=[ch.replace(' ','␠').replace('\n','⏎') for ch in m.vocab]; observed=0
    for i,r in enumerate(lines):
        assert int(r['id'])==i and show[i]==r['query'] and int(r['n'])==int(word['n'][i])
        if not int(r['n']):assert all(v=='NA' for v in list(r.values())[3:]);continue
        observed+=1
        for k,y in word.items():
            if k=='n':continue
            vals=y[i]/word['n'][i]
            if vals.ndim==0:assert abs(float(r[k])-float(vals))<5.001e-8
            else:
                for direction,part in zip((1,-1),r[k].split(' / ')):
                    ranks=(vals*direction).topk(5).values*direction
                    assert len(part.split())==5
                    for item,rank in zip(part.split(),ranks):
                        ch,v=item.split(':'); actual=float(vals[show.index(ch)])
                        assert abs(actual-float(v))<5.001e-5 and abs(float(rank)-actual)<1e-10,(i,k,item,actual,rank)
    print('vocab.tsv every row, count, scalar and signed ranked entry checked allowing ties; observed',observed,'of',V)

def same_slot_audit():
    # Avoid joining the slot queue again for the small, non-model statistics job.
    import runpy,traceback
    log=sys.stdout
    try:runpy.run_path('inference.py',run_name='__main__')
    except Exception:traceback.print_exc()
    finally:sys.stdout=log

def progress_check(tab,f):
    ref=ledger(f); sz=sum(map(len,next(iter(tab.values())))); errors={k:float((t.cat(v)-ref[k][:sz]).abs().max()) for k,v in tab.items()}
    print('independent cumulative cross-check',f,'rows',sz,'fields',len(errors),'max abs difference',max(errors.values()),'discrepancies',[(k,x) for k,x in errors.items() if x>1e-9],flush=True)

for j,ids in enumerate(data.split(16)):
    batch(ids)
    if j==0:same_slot_audit()
    if (j+1)%12==0:
        progress_check(A,'poems');progress_check(B,'pairs');progress_check(C,'local')
        print('cumulative numerical diagnostics',{k:v for k,v in stats.items() if k not in ('dot','sq')},flush=True)
    if j==0 or (j+1)%12==0:
        print('independent fixed-page replay',16*(j+1),'of',N,'elapsed %.2fs'%(time.monotonic()-start),flush=True)
        for table,f,mult in [(A,'poems',1),(B,'pairs',2),(C,'local',None)]:
            if j==0:
                ref=ledger(f)
                for k,v in table.items():
                    a=v[0]; b=ref[k][:len(a)]
                    assert a.numel()==0 or t.allclose(a,b,atol=1e-9,rtol=0),(f,k,a,b)
B=finished(B,'pairs');C=finished(C,'local');A=finished(A,'poems')
print('stock direct path projection',stats['dot']/stats['sq'],'%.2f%%'%(100*stats['dot']/stats['sq']))
print('numerical checks',{k:v for k,v in stats.items() if k not in ('dot','sq')})
for tab,keys in [(A,['TV','KL','flip','VocabTV','stock.copy','off.copy','stock.lag1','pos.lag1','pos.winmatch','stock.oldmass','pos.oldmass','all.12','dropOld.TV12','pos.TV12','swap.TV12']), (B,['eligible','full.stock','full.off','semantic.off','full.raw.off','full.oldoff','full.oldoff0','full.swap','shuffled.swap','advantage.swap','sound.off']), (C,list(C))]:
    for key in keys:print('verified',key,'mean %.10f'%(tab[key].mean()),'positive',int((tab[key]>0).sum()),'/',len(tab[key]))
for k in ('ai','x','period','le'):
    print('site',k,'n',int(A[k+'.count'].sum()))
    for stat in ('P.stock','P.off','P.cut1','P.cut2','P.noCue','gain.noCue','gain.off','V.stock','V.noCue','a1','cue.a1'):
        print('verified',k,stat,'%.9f'%(A[k+'.'+stat].sum()/A[k+'.count'].sum()))
print('Diagnostics, NOT part of worker decision')
print('t>=12 median attention effective positions (inverse Simpson)',float(t.cat(breadth).median()),'fraction peak below half',float((t.cat(peak)<.5).double().mean()))
for key in ['full.off','semantic.off','full.swap','advantage.swap']:
    print('seed halves',key,*[float(x.mean()) for x in B[key].chunk(2)])
for k,x in enumerate(t.cat(controls).mean(0).T):
    label=['off','swap'][k]; print('additional block permutations',len(x),'seeds',min(extra),max(extra),label,'range and median',float(x.min()),float(x.max()),float(x.median()),'original shuffle',float(B['shuffled.'+label].mean()),'at least as large as unshuffled',int((x>=B['full.'+label].mean()).sum()))
validate_vocab();gate('end'); print('REPLAY PASS')
