"""D72-v paired B test, natural sites, and posthoc receiver challenges.
Implementation: recompute the stock prefix once, extract a single row per item,
carry alternative states in an extra batch dimension. No D72 code used.
"""
import sys
sys.dont_write_bytecode=True
from engine import *
from audit_a import boot
RNG=t.Generator().manual_seed(72025)
_advance=t.randint(2048,(1000,2048),generator=RNG)
paired_indices=t.randint(512,(1000,512),generator=RNG)
holdout_indices=t.randint(2048,(1000,2048),generator=RNG)
pron=E[[i,you]].mean(0)

def pack(x,last):
    # Use stock scores, full causal prefix. Evaluate any subset of sites at arbitrary t.
    T=x.shape[1]; b=t.arange(len(x)); r=Bag(x=x,y=last,b=b,T=T); assert last.min()>=1
    r.zero=m.embed[x]; h=E[x]; r.att=[];r.vec=[];r.w=[];r.h=h
    for j in (0,1):
        n=hd(0,j); a=m._scores(h,n,j).softmax(-1); vo=mul(mul(h,n+'.v'),n+'.o');w=a @ vo
        r.att.append(a[b,last]);r.vec.append(vo);r.w.append(w[b,last]);r.zero=r.zero+w
    r.cur=r.zero[b,last];r.causal=t.arange(T)[None,:]<=last[:,None]
    r.stock=read(x,r.zero)
    return r

def replace(r,j,mode,alt=pron):
    # Re-form ALL attention logits on the edited sequence for this one output;
    # only the previous K input changes. Compose V independently at attended input.
    b,k=r.b,r.y; n=hd(0,j); h=r.h.clone();h[b,k-1]=alt
    if 'K' in mode:
        query=mul(r.h[b,k],n+'.q');key=mul(h,n+'.k'); kk=t.cat([shift(key[:,:,:H]),key[:,:,H:]],2)
        scores=(kk@query[:,:,None]).squeeze(-1)/scale+W['position.'+str(j)][k,:r.T]
        a=scores.masked_fill(~r.causal,-t.inf).softmax(-1)
    else:a=r.att[j]
    content=h if 'V' in mode else r.h
    update=mul(mul((a[:,None,:]@content).squeeze(1),n+'.v'),n+'.o')
    return r.cur-r.w[j]+update,a[b,k-1]

def evaluate(r,pre):
    b,k=r.b,r.y; idx=t.arange(r.T); selfkey=(idx[None,:]==k[:,None]);past=(idx[None,:]<k[:,None]);
    def layer(q,history,j,n):
        # Key projection from current row used only in second half of its own key.
        uq=mul(q,n+'.q');k0=mul(history,n+'.k');ka,kb=uq.chunk(2,-1)
        left=ka@shift(k0[:,:,:H]).transpose(1,2)
        right=kb@k0[:,:,H:].transpose(1,2)
        diagonal=(kb*F.linear(q,W[n+'.k'][H:])).sum(-1)
        right=t.where(selfkey[:,None],diagonal[:,:,None],right)
        scores=((left+right)/scale+W['position.'+str(j)][k,None,:r.T]).masked_fill(~r.causal[:,None,:],-t.inf)
        if n=='pointer':return scores
        a=scores.softmax(-1); virt=(a*past[:,None]) @ history+(a*selfkey[:,None]).sum(-1,True)*q
        return mul(mul(virt,n+'.v'),n+'.o')
    m0=fc(pre,0); y=pre+m0; mid=norm(y)
    u,v=[layer(mid,r.stock.mid,j,hd(1,j)) for j in (0,1)]
    z=y+(u+v);m1=fc(z,1);out=z+m1;end=norm(out)
    logits=end@m.unembed.T+W['bias'][k,None,:];floor=logits.softmax(2)
    pointer=layer(end,r.stock.end,2,'pointer');joint=t.cat([logits,pointer],2).softmax(-1)
    prob=joint[:,:,:V].scatter_add(2,r.x[:,None].expand_as(pointer),joint[:,:,V:])
    return Bag(f=floor,p=prob,w=floor/floor[:,:,words].sum(-1,True),logit=logits,parts=(pre,m0,u,v,m1),end=end,raw=out)

def test_stock(r,y):
    err=max(float((getattr(y,name)[:,0]-getattr(r.stock,name)[r.b,r.y]).abs().max()) for name in ('f','p','logit','w'))
    assert err<1e-9,err
    return err

def verify_edit(r,y,pre,k):
    # Check compact branch vs direct complete recomputation changing only that single row.
    edited=r.zero.clone();edited[r.b,r.y]=pre[:,k];z=read(r.x,edited)
    err=max(float((getattr(y,name)[:,k]-getattr(z,name)[r.b,r.y]).abs().max()) for name in ('f','p','logit','w'))
    assert err<1e-9,err
    return err

def matched(data):
    log('H3 512 paired B stems (24 tokens), margins 你 minus 我. Metrics: loss, floor(你)%, full%, one-back.')
    for name in '愛疼想給月':
        samples=[]; err=0; q=m.id[name]
        for d in data[:512,:24].split(32):
            # Group by former pronoun rather than alternating.
            x=t.cat([t.cat([d,t.tensor([[p,q]]).expand(len(d),2)],1) for p in (i,you)])
            r=pack(x,t.full((len(x),),25));b=r.b
            alternatives=[(r.cur,r.att[0][:,-2])]+[replace(r,j,mode) for j,mode in [(0,'K'),(0,'V'),(0,'KV'),(1,'KV')]]
            pre=t.stack([a[0] for a in alternatives],1); one=t.stack([a[1] for a in alternatives],1)
            y=evaluate(r,pre);err=max(err,test_stock(r,y))
            if not samples:err=max(err,verify_edit(r,y,pre,3))
            # At the final query, H0KV removes every L0H0 route from the preceding identity.
            write=pre[:,3]-r.cur+r.w[0];assert (write[:len(d)]-write[len(d):]).abs().max()<1e-10
            samples.append(t.stack([y.logit[:,:,you]-y.logit[:,:,i],100*y.f[:,:,you],100*y.p[:,:,you],one],-1).reshape(2,len(d),5,4))
        raw=t.cat(samples,1); diff=raw[0,:,:,0]-raw[1,:,:,0];gg=diff[:,0]; loss=gg[:,None]-diff
        for n,mode in enumerate(['stock','H0K','H0V','H0KV','H1KV']):
            M=raw[:,:,n].mean(1);rho=100*loss[:,n].mean()/gg.mean()
            log(name,mode,f'G {diff[:,n].mean():+.4f} lost {rho:.2f}% floor {M[0,1]:.3f}/{M[1,1]:.3f} full {M[0,2]:.3f}/{M[1,2]:.3f} one {M[0,3]:.4f}/{M[1,3]:.4f}')
        if name=='愛':
            l=boot(loss[:,3],t.ones_like(gg),paired_indices);rat=boot(loss[:,3]*100,gg,paired_indices)
            log('H3 愛 loss nats',fmt(l),'fraction (percent; paired interval)',*[f'{x:.2f}%' for x in rat],'V/KV',float(loss[:,2].sum()/loss[:,3].sum()))
            ok=gg.mean()>1 and rat[0]>=25 and l[1]>0 and loss[:,2].sum()>=.5*loss[:,3].sum()
            log('H3 G>1, loss >=25%, CI positive, V >= half:',bool(ok))
        log('stock & one-site check',err,tm())
    return bool(ok)

def natural(data,winner):
    a,b,c,delta=winner; avg=E[data[words[data]]].mean(0)
    def where(src,dst):
        mask=(data[:,:-1]==src)&(data[:,1:]==dst);row,k=t.where(mask);return row,k+1
    for src in (i,you):
        row,k=where(src,ai); s=[]
        for ids,kk in zip(row.split(24),k.split(24)):
            r=pack(data[ids,:int(kk.max())+1],kk);ap=t.stack([r.cur,replace(r,0,'KV')[0]],1); y=evaluate(r,ap);test_stock(r,y)
            s.append(100*y.f[:,:,you])
        log('B natural',m.vocab[src]+'愛',len(k),'stock vs H0KV',*[f'{z:.3f}%' for z in t.cat(s).mean(0)])
    row,k=where(a,b); attention=[]; readouts=[];paths=[]; grid=[];errs=[]
    # H4 and additional challenge: substitute every value vector at the SAME attention on all natural B hits.
    for ids,kk in zip(row.split(12),k.split(12)):
        r=pack(data[ids,:int(kk.max())+1],kk);mass=r.att[0][r.b,kk-1];attention.append(mass)
        prev=replace(r,0,'V',t.zeros(D))[0];sel=r.att[0][r.b,kk]
        self_ablate=r.cur-sel[:,None]*r.vec[0][r.b,kk]
        stack=t.stack([r.cur,prev,replace(r,0,'V',avg)[0],self_ablate,replace(r,1,'V',t.zeros(D))[0]],1)
        y=evaluate(r,stack);errs.append(test_stock(r,y));errs.append(verify_edit(r,y,stack,1))
        readouts.append(100*t.stack([y.f[:,:,c],y.p[:,:,c],y.w[:,:,c]],2))
        u=m.unembed[c]-m.unembed[dot]; rem=(1/denom(y.raw[:,1])-1/denom(y.raw[:,0]))*(y.raw[:,1]@u).unsqueeze(-1)
        comp=t.stack([((p[:,1]-p[:,0])@u)/denom(y.raw[:,0]).squeeze(-1) for p in y.parts],-1);total=(y.end[:,1]-y.end[:,0])@u
        assert (comp.sum(-1)+rem[:,0]-total).abs().max()<1e-9
        paths.append(t.cat([comp,rem,total[:,None]],1))
        all_alts=prev[:,None]+mass[:,None,None]*Z[0][None]; v=evaluate(r,all_alts);grid.append(v.f[:,:,c].clone())
        assert (v.p[:,a]-y.p[:,0]).abs().max()<1e-9
        del v
    log('H4 B',m.decode([a,b,c]),'n',len(k),'poems',len(row.unique()),'mean one-back',f'{t.cat(attention).mean():.4f}','stock/patch maxerr',max(errs))
    score=t.cat(readouts); changes=[]
    for j,name in enumerate(['stock','prev','mean','self','h1prev']):
        point=score[:,j].mean(0);delta_vals=score[:,j,0]-score[:,0,0]
        n=t.bincount(row,minlength=len(data)).double(); pooled=t.bincount(row,weights=delta_vals,minlength=len(data))
        ci=boot(pooled,n,holdout_indices);changes.append(ci)
        log('H4 B',name,'floor/full/conditional',*[f'{x:.4f}%' for x in point],'Δpp CI',*[f'{x:+.4f}' for x in ci])
    log('H4 path changes: pre MLP0 L1H0 L1H1 MLP1 RMS total',*[f'{y:+.4f}' for y in t.cat(paths).mean(0)])
    g=t.cat(grid);mn=g.mean(0); log('Supplementary challenge: actual B preceding value rank by mean P('+m.vocab[c]+')',int(1+(mn>mn[a]).sum()),'of',len(mn),'median across values %',float(100*mn.median()),'top',m.decode(mn.topk(5).indices.tolist()))
    ok=len(k)>=50 and abs(changes[1][0])>=2 and all(d*delta>0 for tri in changes[1:3] for d in tri);log('H4 sign/delta/replication',ok,tm());return ok

def receiver(stems):
    log('Exploratory: 32 extra stems, B seeds 4212049..4212080; rank 的 across 384 V replacements, cross targets 音候月兒亮')
    targ=m.encode('音候月兒亮')
    for qid,goal in zip(m.encode('聲時歲花月'),targ):
        for src,alt in [(yi,de),(de,yi)]:
            chunks=[];err=0
            for d in stems.split(8):
                x=t.cat([d,t.tensor([[src,qid]]).expand(len(d),-1)],1);r=pack(x,t.full((len(d),),25))
                stock=r.cur; k=replace(r,0,'K',E[alt])[0]; kv=replace(r,0,'KV',E[alt])[0];mass=r.att[0][:,-2]
                pre=t.cat([t.stack([stock,k,kv],1),stock[:,None]+mass[:,None,None]*(Z[0]-Z[0][src])[None]],1)
                y=evaluate(r,pre);err=max(err,test_stock(r,y));chunks.append(y.f.sum(0)/len(stems));del y
            res=sum(chunks); values=res[3:];vec=values[:,goal];rank=int(1+(vec>vec[de]).sum()); assert abs(res[0,goal]-vec[src])<1e-9
            log('grid',m.decode([src,qid,goal]),f'stock {100*res[0,goal]:.3f}% K {100*res[1,goal]:.3f}% V {100*vec[alt]:.3f}% KV {100*res[2,goal]:.3f}% rank {rank}/384 cross',*[f'{val:+.3f}' for val in (values[de,targ]-values[yi,targ])*100],'err',err)

if __name__=='__main__':
    winner=json.loads(Path('winner.json').read_text());log('independently selected from A:',winner)
    pages=archive('B',2080);B=pages[:2048]
    with gzip.open(ARCH/'poems-on.jsonl.gz','rt') as f:seen={json.loads(s)[:80] for s in itertools.islice(f,2048)}
    log('A/B exact page overlap on t0..79',sum(m.decode(row) in seen for row in B.tolist()),'distinct B',len(t.unique(B,dim=0)))
    h3=matched(B);h4=natural(B,winner);results=json.loads(Path('scoreA.json').read_text())+[h3,h4];log('D72-v independent score',results,f'{sum(results)}/4',tm())
    receiver(pages[2048:,:24]);log('D72-v B and grid done',tm(),'stock end',checkweights())
