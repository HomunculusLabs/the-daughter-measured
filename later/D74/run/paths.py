"""Nested path-patching game, inspired by D34 C1. Only past states switch for L1.

Outer coalition bits: H00 H01 H10 H11. Inner: V2 V1 ownK2 shiftK2 ownK1 shiftK1.
The key at j contains the shifted half from j-1 and the own half from j. Thus
altering the last two states before the period changes FOUR half scores and
TWO value vectors. This separation avoids treating the period's key as fixed.
"""
from est import *
PLAYERS=['V2(愛)','V1(你)','ownK2','shiftK2','ownK1','shiftK1']
SW=((th.arange(64)[:,None] >> th.arange(6)) & 1).double()

def close(y,t):
    # y includes L1 attention but not L1 MLP. Pointer off, sampler law.
    v=(rms(y+mlp(y,1))@m.unembed.T+w['bias'][t])/TEMP
    v[...,UNK]=-INF
    return v[...,OPEN]-v[...,1:].logsumexp(-1) # OPEN==0

def logit_at(pg,t):
    r=th.arange(len(t)); return th.logit(draw(pg.read()[2][r,t])[:,OPEN])

def field(g,h,n,i,t):
    q=lin(h,n,'q'); k=keys(g,n); v=lin(g,n,'v')
    z=(k@q[:,:,None]).squeeze(-1)/R+w['position.'+str(i)][t,:g.size(1)]
    return z.masked_fill(TIME[:g.size(1)]>t[:,None],-INF),v

def nested(real,other,t):
    b=len(t); r=th.arange(b); pages=[Page(other),Page(real)]
    truth=[logit_at(p,t) for p in pages]
    f=th.zeros(16,b); phi=th.zeros(6,b); err=0.
    # h at current location is recomputed from the two independently patched L0 writes.
    for a,c in itertools.product((0,1),repeat=2):
        x=m.embed[real[r,t]]+(pages[a].h0[r,t]+pages[c].h1[r,t]); x=x+mlp(x,0); h=rms(x)
        g=[]
        for p in pages:
            z=p.h.clone(); z[r,t]=h; g.append(z)
        # H11 reads either prior page. Its query and own state are shared.
        o=[]
        for z in g:
            s,v=field(z,h,C,1,t); o.append(lin((s.softmax(-1)[:,None]@v)[:,0],C,'o'))
        # H10, switch each input to V and K separately. Do not change earlier attention.
        s,v=field(g[0],h,A,0,t); s1,v1=field(g[1],h,A,0,t)
        scoremix=s[:,None,:].expand(-1,64,-1).clone(); q=lin(h,A,'q'); dv=[]
        for k,L in enumerate([2,1]):
            diff=g[1][r,t-L]-g[0][r,t-L]; dk=lin(diff,A,'k')*q/R
            scoremix[r,:,t-L] += dk[:,64:].sum(-1)[:,None]*SW[:,2+2*k]
            scoremix[r,:,t-L+1] += dk[:,:64].sum(-1)[:,None]*SW[:,3+2*k]
            dv.append(lin(diff,A,'v'))
        att=scoremix.softmax(-1); aV=att@v
        for k,L in enumerate([2,1]):
            aV += (att[r,:,t-L]*SW[:,k])[:,:,None]*dv[k][:,None]
        u=lin(aV,A,'o').transpose(0,1)
        ref=lin((s1.softmax(-1)[:,None]@v1)[:,0],A,'o')
        err=max(err,float((u[-1]-ref).abs().max()))
        for d in (0,1):
            mask=a+2*c+8*d
            inner=close(x+u+o[d],t)
            f[mask],f[mask+4]=inner[0],inner[-1]
            phi+=shapley(inner,6)/(4*math.comb(3,mask.bit_count()))
    sh=shapley(f,4)
    err=max(err,float((f[0]-truth[0]).abs().max()),float((f[-1]-truth[1]).abs().max()),float((sh.sum(0)-f[-1]+f[0]).abs().max()),float((phi.sum(0)-sh[2]).abs().max()))
    # Input factorial: real 愛 only, real 你 only; donor may coincide with one letter.
    partial=[]
    for L in [2,1]:
        q=other.clone(); q[r,t-L]=real[r,t-L]; partial.append(logit_at(Page(q),t))
    # A cut is a separate estimand: zero at the final position, keep all earlier keys and other heads intact.
    cut=[]; mix=[]; cutmix=[]; attention=[]
    for p in pages:
        cut.append(close(p.x[r,t]+p.other[r,t],t))
        mix.append(draw(p.read()[0][r,t].log())[:,OPEN]); uu=p.out.clone(); uu[r,t]=0
        cutmix.append(draw(p.read(p.end(uu))[0][r,t].log())[:,OPEN])
        attention.append(th.stack([p.a[r,t,t-L] for L in (2,1,0)]))
    return th.cat([f,sh,phi,th.stack(partial+cut+mix+cutmix),*attention],0).T,err

def patching(stock,cal):
    who,t=love(stock).nonzero(as_tuple=True); ids=stock[who]
    pooli,poolt=((cal==DOT)&(~love(cal))&(TIME>=3)&(~th.isin(cal.roll(2,1),SIGNS))&(~th.isin(cal.roll(1,1),SIGNS))).nonzero(as_tuple=True)
    ix=th.randint(len(pooli),(len(who),),generator=th.Generator().manual_seed(74222)); ii,tt=pooli[ix],poolt[ix]
    donor=ids.clone(); r=th.arange(len(who))
    for L in (2,1): donor[r,t-L]=cal[ii,tt-L]
    assert ((ids!=donor).sum(-1)>0).all() and not (donor==UNK).any()
    print('\nH3/H4 ACTUAL 愛你。 versus other ending; T=0.85; ~ log odds, pointer off unless labeled mixed')
    print('sites',len(who),'poems',who.unique().numel(),'donor pool',len(pooli),'draw seed 74222')
    rows=[]; err=0
    for k in r.split(B):
        x,e=nested(ids[k],donor[k],t[k]); rows.append(x); err=max(err,e)
    gate('inner all-real writes, endpoints vs plain forward, both Shapley sums',err,1e-9)
    x=th.cat(rows); assert x.shape==(len(r),40)
    diff=x[:,15]-x[:,0]
    shared=siteavg(th.cat([x,x[:,[0,15,28,29]].sigmoid()],1),who).T
    f=shared[:16]; delta=f[-1]-f[0]; sh=shared[16:20]; sub=shared[20:26]
    print('sites with same first character',int((donor[r,t-2]==AI).sum()),'same last character',int((donor[r,t-1]==NI).sum()))
    table('counterfactuals (site means, then poem bootstrap)',{
        'P(~) actual':shared[41],'P(~) donor':shared[40], 'gain nats':delta,
        'P(~) actual final H10 zero':shared[43], 'P(~) donor final H10 zero':shared[42],
        'gain nats final H10 zero':shared[29]-shared[28],
        'input gain restoring 愛 alone':shared[26]-f[0], 'input gain restoring 你 alone':shared[27]-f[0],
        'input log-odds interaction':f[-1]-shared[26]-shared[27]+f[0],
        'mixed P(~) actual':shared[31], 'mixed P(~) donor':shared[30],
        'mixed P(~) actual final H10 zero':shared[33], 'mixed P(~) donor final H10 zero':shared[32],
        'mixed differential effect off-on':(shared[33]-shared[32])-(shared[31]-shared[30])})
    print('Shapley in nats | share | isolated gain | loss on withholding, nats')
    for i,name in enumerate(['L0H0','L0H1','L1H0','L1H1']):
        print(f' {name:8s}',fmt(sh[i]),fmt(sh[i]/delta),fmt(f[1<<i]-f[0]),fmt(f[15]-f[15^(1<<i)]))
    print('within L1H0: nats | signed fraction of head | fraction of full')
    for lbl,vec in zip(PLAYERS+['V_all','K_all','source2','source1'],list(sub)+[sub[:2].sum(0),sub[2:].sum(0),sub[0]+sub[2]+sub[3],sub[1]+sub[4]+sub[5]]):
        print(f' {lbl:14s}',fmt(vec),fmt(vec/sh[2]),fmt(vec/delta))
    table('Attention probabilities at the final 。 (natural unpatched corners)',dict(zip(['donor 2','donor 1','donor self','actual 2','actual 1','actual self'],shared[34:40])))
    table('H4 contrasts (nats)',{'V1 minus half-head':sub[1]-.5*sh[2],'V1 minus V2':sub[1]-sub[0]})
    print('slice stability: n, full, H10, V2, V1, K sum, attention at 愛 and 你')
    for tag,mask in [('firstHalf',who<N//2),('secondHalf',who>=N//2),('neither donor letter matches',(donor[r,t-1]!=NI)&(donor[r,t-2]!=AI)),('donor X你',donor[r,t-1]==NI),('short: starts 愛',th.isin(ids[r,t-3],SIGNS)),('longer: nonmark before 愛',~th.isin(ids[r,t-3],SIGNS)),('我愛你。',ids[r,t-3]==ME)]:
        print(tag,int(mask.sum()),' '.join(f'{val(z[mask]):.5f}' for z in (diff,x[:,18],x[:,20],x[:,21],x[:,22:26].sum(-1),x[:,37],x[:,38])))
    with open('endings.tsv','w') as out:
        print('seed','t','donor_seed','donor_t','ending',*['f'+str(i) for i in range(16)],'L0H0','L0H1','L1H0','L1H1',*PLAYERS,'restore2','restore1','cut_donor','cut_actual','pd','pa','pd_cut','pa_cut','ad2','ad1','ad0','aa2','aa1','aa0',sep='\t',file=out)
        for j,row in enumerate(x.tolist()):
            print(FIRST+int(who[j]),int(t[j]),PILOT+int(ii[j]),int(tt[j]),ch(donor[j,t[j]-2])+ch(donor[j,t[j]-1]),*[f'{z:.10g}' for z in row],sep='\t',file=out)
    pass3=bool(delta[0]>.50 and (sh[2]/delta)[0]>=.20 and lo(delta)>0 and lo(sh[2]/delta)>0)
    pass4=bool(pass3 and lo(sub[1]-.5*sh[2])>0 and lo(sub[1]-sub[0])>0)
    print('H3 >0.50 nats and share >=0.20 with positive lower bounds:',pass3)
    print('H4 0.50 majority V1 and beats V2 with positive lower bounds and H3:',pass4)
    return pass3,pass4
