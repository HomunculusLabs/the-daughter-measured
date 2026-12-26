"""Re-derive D, C5 and the search on CPU. No worker code or worker traces."""
import sys
sys.dont_write_bytecode=True
from analyze import R,F,Path,t,integrity,stamp,text,census,rng,ci,resample,start

def rms(x):return x/(x.square().mean(-1,keepdim=True)+1.e-6).sqrt()

def fan(m,prior,choices,embed):
    # A tree in one tensor: the stem nodes, THEN all leaf nodes (every lexical token,
    # plus one edited cat). Every node reads the common stem causally and only
    # the leaves have a nonzero attention weight in the extra self column.
    n=len(prior); idx=t.arange(n+len(choices)).clamp(max=n)
    parent=(idx-1);W=m.W;mask=t.arange(n+1)[None,:]>idx[:,None]
    def route(values,name,r):
        q=values@W[name+'.q'].T;k=values@W[name+'.k'].T
        k[:,:64]=k[parent,:64];k[0,:64]=0
        z=t.cat((q@k[:n].T,(q*k).sum(1,keepdim=True)),1)/128**.5+W['position.'+str(r)][idx,:n+1]
        return z.masked_fill(mask,-t.inf)
    x=t.cat((m.embed[prior],embed))
    for layer in ('layers.0','layers.1'):
        h=rms(x);out=x
        for j in (0,1):
            name=layer+'.heads.'+str(j)
            a=route(h,name,j).softmax(1); v=h@W[name+'.v'].T
            out=out+(a[:,:n]@v[:n]+a[:,n:]*v)@W[name+'.o'].T
        x=out+(rms(out)@W[layer+'.first'].T).clamp_min(0)@W[layer+'.second'].T
    x=rms(x);logits=x[n:]@m.unembed.T+W['bias'][n]
    weights=t.cat((logits,route(x,'pointer',2)[n:]),dim=1).softmax(1)
    # Explicit vocabulary map for the prefix copy destinations.
    p=weights[:,:384]+weights[:,384:-1]@t.nn.functional.one_hot(prior,384).double()
    p[t.arange(len(choices)),choices]+=weights[:,-1]
    return p

def reading(m,ids,base,lex):
    g=rng(base+5);N=len(ids);cat=m.id['貓'];luck=m.id['幸'];choices=t.tensor(sorted(lex)+[cat]);X=m.embed[choices]
    D=m.W['descriptors'];X[-1]-=m.W['input.meaning'][:,88:90]@D[88:90,cat]
    comparators=(choices!=cat)&(choices!=luck);labels=choices[comparators]
    d=t.empty(N,2,len(labels),dtype=F);worst=0.;occ=0
    for i,poem in enumerate(ids.tolist()):
        cand=[pos for pos,item in enumerate(poem) if 8<=pos<=68 and item in lex]
        j=cand[int(t.randint(len(cand),(1,),generator=g))];prior=ids[i,:j]
        occ+=int((prior==cat).any());p=fan(m,prior,choices,X)
        if i%100==0 or i==N-1:
            pick=t.tensor([0,2,11,41,100,201,243,300,375,int(t.where(choices==cat)[0][0])]);batch=t.cat((prior.repeat(len(pick),1),choices[pick,None]),1)
            true=m.forward(batch)[:,-1];worst=max(worst,float((p[pick].log()-true).abs().max()))
            assert cat not in prior.tolist();sav=m.embed[cat].clone()
            try:
                m.embed[cat]=X[-1];q=m.forward(batch[-1:])[0,-1]
            finally:m.embed[cat]=sav
            worst=max(worst,float((p[-1].log()-q).abs().max()));assert worst<1e-9
        # Direct KL to midpoint rather than entropy difference.
        p1=p[comparators]
        for ix,p2 in enumerate(p[choices==cat]):
            mid=(p1+p2)*.5
            d[i,ix]=.5*((p1*(p1/mid).log()).sum(1)+(p2*(p2/mid).log()).sum(1))
        if (i+1)%300==0:stamp('fanout',i+1)
    print('D',f'{N:,}','slots;',len(lex),'lexical tokens evaluated;',len(labels),'competitors, prior cat count',occ,'max log error vs stock',worst)
    w=resample(N,base+51)
    # Mann-Whitney rank statistic on distances averaged over the sampled slots.
    for ix,rows,name in [(0,[88,89],'combined'),(0,[88],'living'),(0,[89],'house'),(1,[88,89],'drop input')]:
        y=(D[rows][:,labels]>.3).any(0);z=d[:,ix]
        av=t.cat((z.mean(0,keepdim=True),w@z/N),0)
        sorted_d,order=av.sort(1);assert (sorted_d[:,1:]>sorted_d[:,:-1]).all()
        pos=y[order];neg_before=(~pos).long().cumsum(1);auc=1.-(neg_before*pos).sum(1).double()/(y.sum()*(~y).sum())
        lo,hi=ci(auc[1:]);a=float(auc[0]);print(name,int(y.sum()),f'AUC {a:.3f} 95% [{lo:.3f}, {hi:.3f}] ({a:.8f})')
        if name=='combined':assert a>=.70 and lo>.50
    stamp('D passed: threshold point 0.70; interval >0.50')

def echo(m,ids,base,lex,tests):
    n=len(ids);g=rng(base+7);spots=[]
    for i,row in enumerate(ids.tolist()):
        seen={};pairs=[]
        for pos,token in enumerate(row[:80]):
            if token not in lex:continue
            for prev in seen.setdefault(token,[]):
                if 3<=pos-prev<=40:pairs.append((prev,pos))
            seen[token].append(pos)
        if pairs:spots.append((i,*pairs[int(t.randint(len(pairs),(1,),generator=g))]))
    assert len(spots)==n
    delta=[];before=[];count=len(tests)
    # Group by endpoint, read only the last distribution, using stock forward.
    for end in sorted(set(p[-1] for p in spots)):
        groups=[(i,prev) for i,prev,stop in spots if stop==end]
        for b in range(0,len(groups),4):
            ix,prev=zip(*groups[b:b+4]);block=ids[list(ix),:end+1].unsqueeze(1).repeat(1,1+count,1)
            for pos,s in enumerate(prev):block[pos,1:,s+1]=tests
            result=m.forward(block.flatten(0,1))[:,-1,tests].exp().view(len(prev),count+1,count)
            before.append(result[:,0,0]);delta.append(result[:,1:].diagonal(dim1=1,dim2=2)-result[:,0])
    gm=t.cat(delta).mean(0);b=float(t.cat(before).mean());a=float(gm[0]);r=float(gm[2:].median())
    print('echo',len(spots),'repeated cues',f'before {b:.2e} gain {a:.4f} rare median {r:.4f} clears absolute 0.05 {a>=.05}, relative 0.5 {a/r>=.5}')
    stamp('echo complete')

def beam(m,k):
    # Expand in descending probability order, prune with Python tuple sort.
    cat=m.id['貓'];unk=m.id['＊'];beam=[(m.id['~'],)]
    def scores(seqs):
        parts=[]
        for j in range(0,len(seqs),160):
            parts.append(m.forward(t.tensor(seqs[j:j+160]))[:,-1].clone())
        z=t.cat(parts);z[:,unk]=-t.inf
        return (z/.85).softmax(1)
    q=scores(beam)
    for depth in range(1,9):
        kids=[seq+(w,) for seq,order in zip(beam,q.argsort(1,descending=True)[:,:k].tolist()) for w in order if w!=cat]
        child=scores(kids);best=child[:,cat];ranks=1+(child>best[:,None]).sum(1)
        select=sorted(zip(ranks.tolist(),(-best).tolist(),range(len(kids))))[:64]
        a,_,i=select[0];print('search',k,'width 64 depth',depth,'children',len(kids),'best',a,m.decode(kids[i]))
        if a<=k:
            assert k==200 and m.decode(kids[i])=='~穿著過的';return
        ix=[j for _,_,j in select];q=child[ix];beam=[kids[j] for j in ix]
    assert k==40;print('bounded k=40 search no witness')

if __name__=='__main__':
    sys.stdout=Path('insert.log').open('w',buffering=1);m=start();tests=census(m)
    lex=set(range(384))-set(m.encode('~＊。，？！\n '));assert len(lex)==376
    for tag,base,nr,ne in [('anchor',20261225,300,200),('fresh',957270000,1200,600)]:
        x=text(m,tag);reading(m,x[:nr],base,lex);echo(m,x[nr:nr+ne],base,lex,tests)
    for k in (40,200):beam(m,k)
    integrity();stamp('INSERTIONS AND SEARCH COMPLETE')
