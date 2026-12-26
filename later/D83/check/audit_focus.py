"""Independent current-input and incoming-route interventions. Route by switching
pre-softmax scores and weighted past residuals, not by patching KV tensors.
Brute-force order averaging; attention queries are pulled back through two
halves of the key matrix, past and self values projected after aggregation.
"""
import sys
sys.dont_write_bytecode=True
from audit_model import *

def history(x):
    # Only the first layer is needed for the incoming past of the second layer.
    r=scaled(x)
    for h in range(2):
        key=f'layers.0.heads.{h}'
        a=m._scores(r,key,h).softmax(-1)
        x=x+F.linear(F.linear(a@r,w[key+'.v']),w[key+'.o'])
    return r,scaled(ff(x,0))

def last(x,loc,mem,other=None,codes=None):
    # Arbitrary set of alternatives at the final index loc in each row.
    # Keys take a left contribution through the first half from j-1 and
    # a right contribution through the second half from j, including j=loc.
    T=mem[0].size(1); s=t.arange(T+1); loc3=loc[:,None,None]
    assert loc.min()>=1 and loc.max()<=T
    for l in range(2):
        r=scaled(x)
        past=mem[l]
        for h in range(2):
            kname=f'layers.{l}.heads.{h}.'; bit=1<<(2*l+h)
            q=F.linear(r,w[kname+'q'])
            qprev,qcur=[a@b for a,b in zip(q.chunk(2,-1),w[kname+'k'].chunk(2,0))]
            def affinity(his):
                kp=F.pad(qprev@his.transpose(1,2),(1,0))
                kc=F.pad(qcur@his.transpose(1,2),(0,1))
                return kp+t.where(s==loc3,(qcur*r).sum(-1,keepdim=True),kc)
            dots=affinity(past)
            if other is not None:
                choose=(codes[:,0]&bit).bool()[None,:,None]
                dots=t.where(choose,affinity(other[l]),dots)
            a=dots/math.sqrt(D)+w[f'position.{h}'][loc,:T+1].unsqueeze(1)
            a=a.masked_fill(s>loc3,-t.inf).softmax(-1)
            weights=a.masked_fill(s>=loc3,0.)[...,:T]
            context=weights@past
            if other is not None:
                choose=(codes[:,1]&bit).bool()[None,:,None]
                context=t.where(choose,weights@other[l],context)
            context=context+(a*(s==loc3)).sum(-1,keepdim=True)*r
            x=x+F.linear(F.linear(context,w[kname+'v']),w[kname+'o'])
        x=ff(x,l)
    return (scaled(x)@m.unembed.T+bias).softmax(-1)

def permute_probs(tab):
    # tab: [page, subset mask, ...]; average contributions over orders.
    m0=tab.size(1).bit_length()-1; assert 1<<m0==tab.size(1)
    inc=[[] for _ in range(m0)]
    for order in itertools.permutations(range(m0)):
        pre=0
        for element in order:
            post=pre+(1<<element); inc[element].append(tab[:,post]-tab[:,pre]); pre=post
    ans=t.stack([t.stack(x).mean(0) for x in inc],1)
    close(ans.sum(1),tab[:,-1]-tab[:,0]); return ans

def role(frames,votes):
    ix=t.tensor([j for j,_ in frames]); sub=t.tensor([s for _,s in frames]); native=Z[ix,sub]
    print('D first eligible per poem',len(ix),'我',int((native==I).sum()),'你',int((native==N).sum()),'subject positions',int(sub.min()),int(sub.max()))
    assert set(t.where(card[:96,I]!=card[:96,N])[0].tolist())=={2,3}
    # Assemble hybrid subjects by selecting each constituent independently.
    variants=t.stack([it[I if mask&1 else N]+iss[I if mask&2 else N]+iw[I if mask&4 else N] for mask in range(8)])
    close(variants[[0,7]],m.embed[[N,I]])
    fcues=[A,P,M,G]; nc=len(fcues)
    # Route ordering: L0H0 is least significant bit. Final two rows are K and V groups only.
    code=t.tensor([(i,i) for i in range(16)]+[(15,0),(0,15)]).repeat_interleave(nc,dim=0)
    leaders={s:[] for s in votes}; passed={s:True for s in votes}
    for step in (0,1):
        route=[]; subj=[]; err=0.; literal=0.
        for b in range(0,len(ix),24):
            who=ix[b:b+24]; where=sub[b:b+24]; loc=where+step+1; T=int(loc.max())
            idx=t.arange(len(who)); Q=len(idx)
            z=Z[who,:T].clone()
            if step: z[idx,where+1]=Y
            z[t.arange(T)>=loc[:,None]]=0 # discard right-of-query text
            x=m.embed[z][:,None].repeat(1,len(variants),1,1)
            x[idx,:,where,:]=variants
            mem=history(x.flatten(0,1))
            sp=last(m.embed[fcues].expand(Q*8,-1,-1),loc.repeat_interleave(8),mem).view(Q,8,nc,V)
            u,i=[tuple(h[k::8] for h in mem) for k in [0,7]]
            rp=last(m.embed[fcues].repeat(18,1).expand(Q,-1,-1),loc,u,i,code).view(Q,18,nc,V)
            err=max(err,close(rp[:,[0,15]],sp[:,[0,7]]))
            if b==0:
                for v,j in [(N,0),(I,15)]:
                    literal_z=F.pad(z,(0,1)); literal_z[idx,where]=v;literal_z[idx,loc]=A
                    literal=max(literal,close(stock(literal_z)[3][idx,loc],rp[:,j,0]))
            route.append(rp[:,:,:,[N,I]].clone()); subj.append(sp[...,N].clone())
        value=t.cat(route); subprs=t.cat(subj); p=value[:,:16,:,:,]; p_n=p[...,0]; gap=p_n[:,15]-p_n[:,0]
        phi=permute_probs(p_n); psi=permute_probs(subprs)
        vv=permute_probs(value[:,[0,16,17,15],0,0])
        print('D frame bridge',step,'endpoint maxerr',f'{err:.3g}','vs stock',f'{literal:.3g}',elapsed())
        for j,c in enumerate(fcues):
            print('D',step,m.vocab[c],'P你 after 我 / after 你; P我 after 我 / after 你; gap; head effects',seq(*p[:,[15,0],j,0].mean(0),*p[:,[15,0],j,1].mean(0),gap[:,j].mean(),*phi[:,:,j].mean(0)))
        for k in range(16):print('D coalition',step,format(k,'04b')[::-1],seq(*p[:,k,0].mean(0)))
        bt=boot(len(ix),10+step); g=gap[:,0]
        print('D',step,'P你 gap',ci(bt,g),'L0H0 share',ci(bt,phi[:,0,0],g),'values share',ci(bt,vv[:,1],g),'subject tag/sound/own',seq(*(psi[:,:,0].sum(0)/g.sum())))
        for s,sl in sels.items():
            cut=t.isin(ix,t.arange(n)[sl]); lead=int(phi[cut,:,0].mean(0).argmax()); leaders[s].append(lead)
            fraction=phi[cut,lead,0].sum()/g[cut].sum(); passed[s] &= bool(g[cut].mean()>=.30 and fraction>=.50)
            print('D',s,step,'n',int(cut.sum()),'leader',lead,'gap/share',seq(g[cut].mean(),fraction))
    for s in votes: votes[s]['D']=int(passed[s] and len(set(leaders[s]))==1)

def marks(votes):
    low=card[:96].amin(1); active=t.where(card[:96,A]!=low)[0].tolist()
    assert t.equal(card[:96]>.30,card[:96]!=low[:,None])
    pairs=list(itertools.combinations(active,2)); keys=['intact','own','card','sound']+active+pairs
    print('B active',active,'all pairs',len(pairs))
    variants=[m.embed[A],ic[A],iw[A],iw[A]+it[A]]
    for k in keys[4:]:
        j=[k] if type(k)==int else list(k); d=card[:,A].clone(); d[j]=low[j]
        variants.append(w['input.meaning']@d+iw[A])
    v=t.stack(variants); nvar=len(keys); arr=[]; pp=[]; err=0.
    for j in range(0,n,24):
        z=Z[j:j+24,:80]; pg,loc=t.where(z==A); assert int(loc.min())>=1
        mem=history(m.embed[z]); pref=tuple(x[pg] for x in mem)
        p=last(v.expand(len(pg),-1,-1),loc,pref)
        if j==0:err=max(err,close(p[:,0],stock(z)[3][pg,loc]))
        arr.append(p[:,:,N].clone()); pp.append(pg+j)
    data=t.cat(arr); pages=t.cat(pp); close(t.bincount(pages,minlength=n).double(),nr)
    sums=t.zeros(n,nvar).index_add_(0,pages,data); drops=sums[:,0:1]-sums; love=keys.index((10,11)); bt=boot(n,4)
    print('B independent current input vs stock, first batch maxerr',f'{err:.3g}',elapsed())
    for k in keys[:4]+active+[(10,11)]:
        idx=keys.index(k); print('B cut',k,'mean',f(data[:,idx].mean()),'loss',ci(bt,drops[:,idx],nr))
    for k in pairs:
        idx=keys.index(k);print('B pair',k,f'{drops[:,idx].sum()/nr.sum():+.6f}')
    for s,sl in sels.items():
        mu=drops[sl].sum(0)/nr[sl].sum(); loss=mu[love]; ranks=mu[-len(pairs):]; place=int((ranks>=loss).sum()); best=int(ranks.argmax())
        print('B',s,'n',int(nr[sl].sum()),'loss',f(loss),'rank',f'{place}/{len(pairs)}','strongest',pairs[best],f(ranks[best]))
        votes[s]['B']=int(loss>=.10 and place/len(pairs)<=.2)

if __name__=='__main__':
    frames=[]
    for j,p in enumerate(poems):
        a=re.search('[我你]愛',p[:-1]);
        if a: frames.append((j,a.start()))
    votes={s:{} for s in sels}
    role(frames,votes); print('D votes',votes,elapsed()); marks(votes)
    print('RESULT',json.dumps(votes));integrity('END audit_focus.py')
