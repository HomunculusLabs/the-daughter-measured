"""Independent D103-v. dpy analyze.py. No study code imports. Full rotated grid;
intact stock past, query family grouped by DONOR, an additional self column;
ordered row Gram and explicit replacement for every control mask.
"""
import sys
sys.dont_write_bytecode=True
import time, math, json, csv, contextlib
from collections import defaultdict
import torch as t
from replay import ROOT,RUN,sha,pins,getmodel,pages,daughter
D=t.float64
B,P,T,R=48,10,81,9
peaks=defaultdict(float)

def check(tag,x,y=0):
    z=t.as_tensor(x,dtype=D)-t.as_tensor(y,dtype=D)
    e=z.abs().max().item()
    assert e<1e-8,(tag,e)
    peaks[tag]=max(peaks[tag],e)

def taps(m,tokens):
    # Five normalizations. Save the inputs at both block boundaries and the final pair.
    stack=[]; fn=daughter.rms_norm
    def tap(x):
        out=fn(x); stack.append((x,out)); return out
    try:
        daughter.rms_norm=tap; m.forward(tokens)
    finally: daughter.rms_norm=fn
    assert len(stack)==5
    return stack

def norm(x): return t.linalg.vector_norm(x,dim=-1,keepdim=True)
def rms(x): return x*t.rsqrt(x.square().mean(-1,keepdim=True)+1e-6)

def end_states(m,ids,block):
    """For each donor j's intact past at t, issue each other poem's current id.
    No sharing of hybrid states between columns. Only after forward do we put
    these answers into target order. Include a sham rotation for all positions.
    """
    W=m.W; pos=t.arange(T); columns=t.arange(P)
    who=(columns[:,None]-columns[None,:])%P # donor, offset -> target
    target=ids[who]; got=t.nn.functional.embedding(target,m.embed)
    nat=taps(m,ids); width=got.size(-1); half=width//2
    blocked=pos[:,None]<=pos[None,:] # exclude *all* slots >= query time, including self
    for layer in range(m.c['layers']):
        past=nat[2*layer][1]; z=rms(got)
        delta=t.zeros_like(got); layerkey='layers.'+str(layer)+'.'
        for head in range(m.c['heads']):
            name=layerkey+'heads.'+str(head)+'.'
            mul=lambda x,part:t.nn.functional.linear(x,W[name+part])
            # Key score is a sum of two dot products; only the right half of the
            # endpoint depends on the branch. The self column is not in donor KV.
            left,right=mul(past,'k').chunk(2,dim=-1)
            left=t.roll(left,1,1); left[:,0]=0
            u,v=mul(z,'q').chunk(2,dim=-1)
            def qk(q,k):return t.bmm(q.flatten(1,2),k.mT).reshape(P,P,T,T)
            bias=W[f'position.{head}'][:T,:T]
            logits=(qk(u,left)+qk(v,right))/math.sqrt(width)+bias
            logits.masked_fill_(blocked,-math.inf)
            own=((u*left[:,None]).sum(-1)+(v*mul(z,'k')[...,half:]).sum(-1))/math.sqrt(width)+bias.diagonal()
            p=t.cat([logits,own.unsqueeze(-1)],dim=-1).softmax(-1)
            hist=t.bmm(p[...,:-1].flatten(1,2),mul(past,'v')).reshape_as(z)
            delta+=mul(hist+p[...,T:]*mul(z,'v'),'o')
        got=got+delta
        h=t.nn.functional.linear(rms(got),W[layerkey+'first']).clamp_min(0)
        got=got+t.nn.functional.linear(h,W[layerkey+'second'])
    donor=(columns[:,None]+columns[None,:])%P # offset, target -> donor
    assert t.equal(who[donor,columns[:,None]],columns.expand(P,P))
    assert t.equal(target[donor,columns[:,None]],ids.expand(P,-1,-1))
    assert not (donor[1:]==columns).any()
    y=got[donor,columns[:,None]]
    allstates=t.stack((y,rms(y))) # depth x shift x target x step x width
    eq=ids[donor[1:]]==ids
    for d in range(2):
        check('stock natural self rotation',allstates[d,0],nat[-1][d])
        check('unchanged donor',allstates[d,1:][eq],nat[-1][d][donor[1:]][eq])
    # Literal prefix checks, all first-block offsets at original positions;
    # last block checks extra positions with independent batched stock calls.
    nlit=0
    if block in (0,B-1):
        for tt in ((0,1,8,40,80) if not block else (2,7,23,57,76)):
            for offset in range(1,P):
                pair=ids[(columns+offset)%P,:tt+1].clone(); pair[:,-1]=ids[:,tt]
                truth=taps(m,pair)[-1]
                for d in range(2): check('literal hybrid block '+str(block),allstates[d,offset,:,tt],truth[d][:,-1])
                nlit+=P
    return allstates.flatten(2,3),int(eq.sum()),nlit

def getmasks(stop,gen):
    # Use order statistics for each (draw,time), ignoring ineligible rows.
    S=stop.view(P,T); counts=S.sum(0); clipped=t.minimum(counts,P-counts)
    ans=[]
    for k,eligible in [(counts,t.ones_like(S)),(clipped,S),(clipped,~S)]:
        vals=t.rand(32,P,T,dtype=D,generator=gen).masked_fill(~eligible,2.)
        order=vals.sort(dim=1).values
        cutoff=order.gather(1,(k-1).clamp_min(0).view(1,1,T).expand(32,1,T))
        mask=(vals<=cutoff)&(k>0)
        assert (mask.sum(1)==k).all() and not (mask&~eligible).any()
        ans.append(mask.flatten(1))
    assert not (ans[1]&ans[2]).any()
    return t.stack(ans),int(clipped.sum()),float((ans[0]&stop).sum())/32

def pr(x):
    # Every single replacement is made on raw rows, centered from scratch.
    z=x-x.mean(-2,keepdim=True)
    cov=z.mT@z
    return (z.square().sum((-2,-1))**2)/cov.square().sum((-2,-1))

def shuffled_repairs(post,ms):
    # Deduplicate masks for efficiency only. Expand back before averaging.
    sel,inverse=t.unique(ms.flatten(0,1).to(t.uint8),dim=0,return_inverse=True)
    acc=[]
    for sub in sel.bool().split(2):
        changed=t.where(sub[:,None,:,None],post[0],post[None,1:])
        acc.append(pr(changed).mean(1))
    return t.cat(acc)[inverse].reshape(3,32)

def measurements(c,Z,top,detail=True):
    # Direct normalized row Gram. For each row sum over both types of partner,
    # then sum each resulting column within the appropriate source token type.
    d=c==2; count=len(c); num=len(Z)
    z=Z-Z.mean(dim=1,keepdim=True)
    A=t.bmm(z,z.mT); energy=A.diagonal(dim1=1,dim2=2).sum(1)
    ed=(z[:,d]**2).sum((1,2))/energy
    A.div_(energy[:,None,None]); diag=A.diagonal(dim1=1,dim2=2).square().clone()
    A.square_()
    q=A.sum((1,2)); stopcol=A@d.to(D); othercol=A@(~d).to(D)
    dd=stopcol[:,d].sum(1); do=othercol[:,d].sum(1)+stopcol[:,~d].sum(1); oo=othercol[:,~d].sum(1)
    check('pair conservation',dd+do+oo,q); check('PR trace vs ordered rows',pr(Z),1/q)
    res={'Q':q,'PR':1/q,'DD':dd,'DO':do,'OO':oo,'eD':ed}
    if not detail:
        res['weight']=2*ed*(1-ed); res['cos2']=do/res['weight']; return res
    r=norm(Z); subD=diag[:,d].sum(1); subO=diag[:,~d].sum(1)
    res.update({'diagD':subD,'diagO':subO,'DDoff':dd-subD,'OOoff':oo-subO,'wDD':dd/ed**2,'energy':energy/count,'normD':r[:,d].mean((1,2)),'normO':r[:,~d].mean((1,2))})
    for k in top:
        pick=(c==k)
        if int(pick.sum())<2:
            res[f'cos_{k}']=res[f'cc2_{k}']=t.full((num,),math.nan,dtype=D); continue
        for vectors,label in ((Z,'raw'),(z,'ctr')):
            u=t.nn.functional.normalize(vectors[:,pick],dim=-1)
            sides=t.bmm(u,u.mT); strict=t.triu_indices(sides.size(1),sides.size(2),offset=1)
            pairs=sides[:,strict[0],strict[1]]
            ave=pairs.mean(1); sq=pairs.square().mean(1)
            if k==2:
                res[label+'cos']=ave; res[label+'cos2']=sq
            if label=='raw': res[f'cos_{k}']=ave
            else: res[f'cc2_{k}']=sq
    credits=t.stack([t.bincount(c,weights=x,minlength=384) for x in A.sum(2)])
    check('per-character sum',credits.sum(1),q); check('full-stop ledger identity',credits[:,2],dd+do/2)
    return res,credits

def patch_accounting(c,M,Z):
    # Compute posthoc terms on the actual patched cloud, not N-M.
    d=c==2
    patch=t.where(d[:,None],Z[0],Z[1:]); all_=measurements(c,t.cat((Z[1:],patch)),None,False)
    splitout={}; terms={}
    for k,v in all_.items():
        a,b=v.chunk(2); terms[k]=(a,b)
        if k in M: check('posthoc mismatch base',a,M[k][1:])
        splitout['M_'+k]=float(a.mean()); splitout['P_'+k]=float(b.mean())
    w,h=terms['weight']; x,y=terms['cos2']
    # Average each pair of change orderings
    splitout['weightPart']=float(((h*x-w*x)+(h*y-w*y)).mean()/2)
    splitout['cosinePart']=float(((w*y-w*x)+(h*y-h*x)).mean()/2)
    check('mixed split',splitout['weightPart']+splitout['cosinePart'],splitout['P_DO']-splitout['M_DO'])
    return splitout

def solve(m,ids,bi,gen,top):
    c=ids.flatten(); d=c==m.id['。']; assert m.id['。']==2
    sel,nkeep,ov=getmasks(d,gen)
    endpoints,same,nlit=end_states(m,ids,bi)
    peak=float((endpoints[1,1:]-endpoints[1,0]).abs().max()); assert peak>1e-6
    first=1032719001+bi*P
    result=dict(first_seed=first,incidental_count=same,changed_peak=peak,stops=int(d.sum()),disjoint_kept=nkeep,overlap=ov)
    credits=[]
    for l,name in enumerate(['pre_','post_']):
        Z=endpoints[l]; n=Z[0]; v=Z[1:]
        measures,bytype=measurements(c,Z,top)
        for key,col in measures.items():
            result[name+'N_'+key]=float(col[0]); result[name+'M_'+key]=float(col[1:].mean())
        credits.append(t.stack([bytype[0],bytype[1:].mean(0)]))
        if not bi:
            sig=t.linalg.svdvals(n-n.mean(0)).square()
            check('SVD',sig.sum()**2/sig.square().sum(),measures['PR'][0])
        a,b=measures['eD'].square()[0],measures['eD'].square()[1:]; r,s=measures['wDD'][0],measures['wDD'][1:]
        result[name+'ddAngle']=float(((a*r-a*s)+(b*r-b*s)).mean()/2)
        result[name+'ddEnergy']=float(((a*r-b*r)+(a*s-b*s)).mean()/2)
        rn,rv=norm(n),norm(v); assert rv.min()>0 and rn.min()>0
        unit=t.nn.functional.normalize(Z,dim=-1)
        if l==0: base=unit
        else: check('same directions across RMS',base,unit)
        direction=unit[0]*rv; radial=unit[1:]*rn
        check('preserve length direction-only',norm(direction),rv); check('take length length-only',norm(radial),rn)
        z={'allDir':direction,'allRad':radial,'allBoth':n,
           'dotDir':t.where(d[:,None],direction,v),'dotRad':t.where(d[:,None],radial,v),
           'dotBoth':t.where(d[:,None],n,v),'unitN':unit[0],'unitM':unit[1:],
           'unitPatch':t.where(d[:,None],unit[0],unit[1:])}
        for k,y in z.items():result[name+k]=float(pr(y).mean())
        result[name+'absNormGap']=float((rn-rv).abs().mean()); result[name+'deltaD']=float((rn-rv)[:,d].mean())
        for k in top:
            single=v.clone(); single[:,c==k]=n[c==k]
            result[name+f'fix_{k}']=float(pr(single).mean())
        check('all natural',result[name+'allBoth'],measures['PR'][0]);check('dot restore',result[name+'fix_2'],result[name+'dotBoth'])
        if l==1:
            repair=patch_accounting(c,measures,Z); repair['first_seed']=first
            check('rebuilt patch PR',repair['P_PR'],result[name+'dotBoth'])
    controls=shuffled_repairs(endpoints[1],sel)
    for j,key in enumerate(['random','trimD','trimO']):result['post_'+key]=float(controls[j].mean())
    return result,repair,t.stack(credits),controls,nlit

def ledger(name):
    with (RUN/name).open() as source: return list(csv.DictReader(source,delimiter='\t'))

def compare(fn,rows):
    old=ledger(fn); assert len(rows)==len(old)==B
    gaps=[]; missing=0
    for i,(new,orig) in enumerate(zip(rows,old)):
        assert set(new)==set(orig),(set(new)^set(orig))
        for k,v in new.items():
            w=float(orig[k]);
            if math.isnan(w):
                assert math.isnan(v) and ('cos_' in k or 'cc2_' in k); missing+=1
            else:
                diff=abs(w-v); assert diff<1e-8,(fn,i,k,w,v)
                gaps.append((diff,i,k))
    print(fn,'matches',len(rows),'blocks x',len(rows[0]),'columns, finite',len(gaps),'paired NA',missing,'max absolute error, block index and key',max(gaps))

def run():
    pins(); start=time.monotonic(); model=getmodel()
    assert (ROOT/'replay.txt').read_text().endswith('REPLAY PASS\n')
    corpus=t.tensor([model.encode(item['text']) for item in pages()]).view(B,P,T)
    counts=corpus.flatten().bincount(minlength=384)
    top=sorted(range(384),key=lambda k:-int(counts[k]))[:10]
    print('Study',RUN.name,'D103 independent grid. Top count IDs',top)
    rg=t.Generator().manual_seed(1032720000)
    rows=[]; extras=[]; splits=[]; masks=[]; literal=0
    for bi,ids in enumerate(corpus):
        row,post,portion,ctl,num=solve(model,ids,bi,rg,top)
        rows.append(row); extras.append(post); splits.append(portion); masks.append(ctl); literal+=num
        if not bi or (bi+1)%8==0: print('computed block',bi+1,'elapsed',round(time.monotonic()-start,2),'s',flush=True)
    print('rotations',B*R,'natural sites',corpus.numel(),'other-prefix endpoints',B*P*T*R,'literal stock checks',literal,'donor-equality matches',sum(r['incidental_count'] for r in rows))
    print('planted sham: use target natural for all hybrids, minimum peak error',min(r['changed_peak'] for r in rows))
    print('actual replacements incl duplicate masks, 32 per block, per rotation, per family:',B*R*32*3)
    for k,v in peaks.items():print(k,'max error',f'{v:.8e}')
    data={'rows':rows,'extras':extras,'credit':t.stack(splits).mean(0).tolist(),'masks':t.stack(masks).tolist(),'counts':counts.tolist(),'top':top,'chars':list(model.vocab)}
    data['rows']=[{k:(None if math.isnan(v) else v) for k,v in row.items()} for row in rows]
    (ROOT/'independent.json').write_text(json.dumps(data,ensure_ascii=False,allow_nan=False))
    compare('blocks.tsv',rows); compare('patch_terms.tsv',extras)
    pins(); print('INDEPENDENT GRID PASS')
if __name__=='__main__':
    with (ROOT/'grid.txt').open('w',buffering=1) as f,contextlib.redirect_stdout(f),t.inference_mode(): run()
