"""D83 registered tests B, D: local card cuts; matched subject swaps, all incoming routes."""
from pages import t, N
from circuit import HEADS, shapley
import itertools, math

NO_SECOND=('L1H0','L1H1','L1MLP')

def local(net,data,bootstrap,ci,gate,clock):
    A,U=net.A,net.N; m=net.m; D=net.desc
    # D15/D26: the switches are column-scaled and row-centered, not literal 0/1s.
    # Use each row's off value without changing the other rows.
    low=D[:96].min(1).values
    assert t.all((D[:96]>.3)|(D[:96]==low[:,None]))
    tags=t.where(D[:96,A]>.3)[0].tolist()
    def unmark(rows): return net.w['input.meaning'][:,rows]@(D[rows,A]-low[rows])
    print('Individual marks in B: >0.3; remove to constant row OFF (D26); entire blocks zeroed as in D39.')
    pairs=list(itertools.combinations(tags,2))
    print('B. natural 愛; remove from final input only; binary tags',tags,'pair count',len(pairs))
    labels=['intact','no-own','no-card','no-sound','no-tags'] + [str(i) for i in tags]+[str(s) for s in pairs]
    strip=[0.,net.oi[A],net.ei[A],net.drop(A,list(range(96,128))),net.drop(A,list(range(96)))]
    strip+= [unmark([i]) for i in tags]+[unmark(list(s)) for s in pairs]
    variants=t.stack([m.embed[A]-z for z in strip]); J=len(variants)
    # A separate row for each observed 愛. The same past is reused for all cuts, incl. the self key's past half.
    rows=[]; pg=[]; h0=[]; err=0.
    freq=t.zeros(net.v); cueprob=t.zeros(net.v)
    for i in range(0,N,32):
        b=data[i:i+32,:-1]; ids=b[:,:-1]
        ix,p=t.where(b[:,1:]==A); p=p+1
        mem,allx=net.past(m.embed[b])
        cue=b[:,1:].reshape(-1)
        freq+=t.bincount(cue,minlength=net.v).double()
        cueprob.scatter_add_(0,cue,net.logits(allx[:,1:]).softmax(-1)[:,:,U].reshape(-1))
        bank=net.bank([r[ix,:-1] for r in mem])
        y=net.branch(variants[None].expand(len(p),-1,-1),p[:,None].expand(-1,J),bank)
        err=max(err,(allx[ix,p]-y[:,0]).abs().max().item())
        pg.append(i+ix); h0.append(y[:,0].clone())
        pred=net.logits(y).softmax(-1)
        rows.append(pred[:,:,[U,net.W,net.m.id['。']]].clone())
    gate('all local endpoints vs natural full forward residual',err)
    P=t.cat(rows); pg=t.cat(pg); states=t.cat(h0)
    assert len(pg)==int((data[:,1:-1]==A).sum())
    means=cueprob/freq.clamp_min(1)
    gate('A full-cue mean vs B intact',means[A]-P[:,0,0].mean())
    for floor in (1,50):
        active=freq>=floor
        print('A full natural cues (positions 1..79) min count',floor,'n=',int(active.sum()),'愛 rank',int(((means>=means[A])&active).sum()),'at least 0.50',int(((means>=.5)&active).sum()))
        print('top', ' '.join(f'{m.vocab[z]}:{int(freq[z])}:{means[z]:.6f}' for z in (means*active).argsort(descending=True)[:8]))
    counts=t.bincount(pg,minlength=N).double()
    sums=t.zeros(N,J).index_add_(0,pg,P[:,:,0]); loss=sums[:,:1]-sums
    w=bootstrap(N,4); j=labels.index(str((10,11)))
    print('cuts | raw floor 你 我 。 | loss of 你 vs intact [95%]')
    for idx,name in enumerate(labels):
        if idx<len(labels)-len(pairs) or idx==j:
            print(name,*(f'{v:.6f}' for v in P[:,idx].mean(0)),ci(w,loss[:,idx],counts))
    print('all two-tag losses (individually not assigned verdicts):')
    best=loss.sum(0)/counts.sum()
    for i in best[-len(pairs):].argsort(descending=True):
        k=int(i)-len(pairs); print(f'{labels[k]} {best[k]:+.6f}')
    for nm,sl in [('whole',slice(None)),('early',slice(None,N//2)),('late',slice(N//2,None))]:
        size=counts[sl].sum(); d=loss[sl].sum(0)/size
        rank=int((d[-len(pairs):]>=d[j]).sum())
        vote=int(float(d[j])>=.10 and rank*5<=len(pairs))
        print(f'VOTES {nm} B={vote} | n={size:.0f} love-loss={d[j]:+.6f} rank={rank}/{len(pairs)}')
    print('Output 你 only: raw P after removal | delta from intact | mean logit removed (nats). No competition removed.')
    tagsU=t.where(D[:96,U]>.3)[0].tolist()
    for k,cut in [('card',net.eo[U]),('own',net.oo[U]),('tags',net.tags[U]),('sound',net.sound[U])]+[(str(i),net.w['output.meaning'][:,i]*(D[i,U]-low[i])) for i in tagsU]:
        u=m.unembed.clone(); u[U]-=cut
        z=net.logits(states,u); p=z.softmax(-1)[:,U]
        shift=net.logits(states)[:,U]-z[:,U]
        print(f'{k} {p.mean():.6f} {p.mean()-P[:,0,0].mean():+.6f} {shift.mean():+.6f}')
    print('B done',clock())

def build_twin(net,data,ix,subject,bridge):
    # subject is zero-based in input. The last possible natural 愛 with room is at 79.
    # When 也 is inserted, a final 愛 can be at 80. Rows after the prefix never leak.
    pos=subject+1+int(bridge)
    b=data[ix,:int(pos.max())].clone()
    if bridge: b.scatter_(1,(subject+1)[:,None],net.Y)
    return b,pos

def check_floor(net,clean,pos):
    c={}; p=net.m.forward(clean,c).exp()
    at=t.arange(len(pos)); cp=c['copy'][at,pos]
    rest=p[at,pos]-t.zeros_like(p[at,pos]).scatter_add_(1,clean,cp)
    return rest/rest.sum(1,keepdim=True)

def subject_experiment(net,data,pages,subject,bridge,bootstrap,ci,gate,clock):
    m=net.m; W,U,A=net.W,net.N,net.A
    dwo,dni=net.desc[:,W],net.desc[:,U]
    assert t.where(dwo[:96]!=dni[:96])[0].tolist()==[2,3]
    units=[net.w['input.meaning'][:,:96]@(dwo-dni)[:96],net.w['input.meaning'][:,96:]@(dwo-dni)[96:],net.oi[W]-net.oi[U]]
    variants=t.stack([m.embed[U]+sum(u for j,u in enumerate(units) if k&(1<<j)) for k in range(8)])
    gate('subject tag+sound+own reconstruction',variants[-1]-m.embed[W])
    cues=[A,net.P,net.M,net.G]; nc=len(cues)
    print('D frame',('X也' if bridge else 'X')+'cue','cues',m.decode(cues),'controls: 疼 月 給')
    # Three exact games. Change incoming banks by head. Also change keys-only or values-only as a group,
    # or one head at a time on the 你 base. A fourth game toggles subject tags, pronunciation, own vector.
    names=[]; out=[]; subs=[]; enderr=0.; e2=0.
    for start in range(0,len(pages),32):
        ix=pages[start:start+32]; s=subject[start:start+32]; n=len(ix); idx=t.arange(n)
        b,pos=build_twin(net,data,ix,s,bridge)
        y=m.embed[cues][None].expand(n,-1,-1); loc=pos[:,None].expand(-1,nc)
        def outputs(bank):
            xx=net.branch(y,loc,bank)
            z=net.logits(xx); pp=z.softmax(-1)
            return t.stack((pp[:,:,U],pp[:,:,W],z[:,:,U]-z[:,:,W]),-1)
        st=[]; banks={}
        for j in range(8):
            x=m.embed[b]; x[idx,s]=variants[j]
            mem,_=net.past(x,NO_SECOND)
            bank=net.bank(mem)
            st.append(outputs(bank))
            if j in (0,7): banks[int(j==7)]=bank
        subs.append(t.stack(st))
        # First batch: literal prompt with no intervention via stock forward and copy subtraction.
        if start==0:
            for bit,person in enumerate((U,W)):
                z=t.nn.functional.pad(b,(0,1)); z[idx,s]=person; z[idx,pos]=A
                ff=check_floor(net,z,pos)
                enderr=max(enderr,float((ff[:,[U,W]]-st[7*bit][:,0,:2]).abs().max()))
        def mix(kmask,vmask):
            tmp={}
            for j in range(4):
                keys=banks[(kmask>>j)&1][j]; vals=banks[(vmask>>j)&1][j]
                tmp[j]=(keys[0],keys[1],vals[2])
            return outputs(tmp)
        tab=t.stack([mix(mask,mask) for mask in range(16)]+[mix(15,0),mix(0,15)] + [mix(1<<j,0) for j in range(4)] + [mix(0,1<<j) for j in range(4)])
        e2=max(e2,float((tab[0]-st[0]).abs().max()),float((tab[15]-st[7]).abs().max()))
        out.append(tab)
    gate('literal stock subject probes (both directions)',enderr); gate('all-past head endpoints vs subject patch',e2)
    P=t.cat(out,1); Q=t.cat(subs,1)
    phi=shapley(P[:16],4); psi=shapley(Q,3); dif=P[15]-P[0]
    gate('D head allocation',phi.sum(0)-dif); gate('D subject allocation',psi.sum(0)-dif)
    g=bootstrap(len(pages),10+int(bridge))
    def fmt(arr): return ' '.join(f'{float(x):+.6f}' for x in arr)
    print('Raw floors: cue | 你 after 我 / after 你 | 我 after 我 / after 你 | gap in 你 | incoming Shapley L0H0 L0H1 L1H0 L1H1 | subject tag sound own')
    for ic,cue in enumerate(cues):
        print(m.vocab[cue],fmt(P[[15,0],:,ic,0].mean(1)),fmt(P[[15,0],:,ic,1].mean(1)),f'{dif[:,ic,0].mean():+.6f}',fmt(phi[:,:,ic,0].mean(1)),fmt(psi[:,:,ic,0].mean(1)))
    d=dif[:,0,0]; print('愛 你-gap CI',ci(g,d),'paired positive',f'{(d>0).double().mean():.6f}','margin change nats',ci(g,dif[:,0,2]))
    print('愛 head route | effect [95%] | share [95%] | alone | full minus others | K-only vs 你 base | V-only vs 你 base | mean logit-margin attribution')
    for j,h in enumerate(HEADS):
        alone=P[1<<j]-P[0]; remove=P[15]-P[15^(1<<j)]; ko=P[18+j]-P[0]; vo=P[22+j]-P[0]
        p=phi[j,:,0,0]
        print(h,ci(g,p),ci(g,p,d),fmt([a[:,0,0].mean() for a in (alone,remove,ko,vo)]+[phi[j,:,0,2].mean()]))
    print('愛 subject input | effect | share | alone | full minus others | margin attribution')
    for j,name in enumerate(('tags2/3','sound','own')):
        p=psi[j,:,0,0]
        print(name,ci(g,p),ci(g,p,d),fmt([(Q[1<<j]-Q[0])[:,0,0].mean(),(Q[7]-Q[7^(1<<j)])[:,0,0].mean(),psi[j,:,0,2].mean()]))
    keys=(P[16]-P[0]+P[15]-P[17])/2; vals=dif-keys
    print('All heads together key/value swap Shapley 你-gap | K | V | V share',ci(g,keys[:,0,0]),ci(g,vals[:,0,0]),ci(g,vals[:,0,0],d))
    print('愛 all incoming route coalitions; 1=我 source 0=你, order L0H0 L0H1 L1H0 L1H1 | P(你) P(我) logit(你)-logit(我)')
    for i in range(16): print(f'{i:04b}'[::-1],fmt(P[i,:,0].mean(0)))
    print('D bridge',int(bridge),'complete',clock())
    return d,phi[:,:,0,0]

def run(net,data,bootstrap,ci,gate,clock):
    local(net,data,bootstrap,ci,gate,clock)
    prev=data[:,:-2]; cue=data[:,1:-1]
    eligible=((prev==net.W)|(prev==net.N))&(cue==net.A)
    ix=t.where(eligible.any(1))[0]; loc=eligible[ix].long().argmax(1)
    assert int(loc.min())>=1
    print('D matched subjects: first eligible per poem, pages',len(ix),'native 我',int((prev[ix,loc]==net.W).sum()),'native 你',int((prev[ix,loc]==net.N).sum()))
    dd=[subject_experiment(net,data,ix,loc,bridge,bootstrap,ci,gate,clock) for bridge in (False,True)]
    for nm,cut in [('whole',ix>=0),('early',ix<N//2),('late',ix>=N//2)]:
        leads=[]; passed=True
        for j,(d,phi) in enumerate(dd):
            mean=d[cut].mean().item(); effects=phi[:,cut].mean(1)
            top=int(effects.argmax()); leads.append(top); frac=effects[top].item()/mean
            passed &= mean>=.30 and frac>=.5
            print(f'D {nm} bridge={j} n={int(cut.sum())} gap={mean:.6f} head={HEADS[top]} share={frac:.6f}')
        print(f'VOTES {nm} D={int(passed and leads[0]==leads[1])}')
    print('END FOCUS',clock())
