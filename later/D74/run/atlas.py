"""D74 atlas: input distributions, global and isolated interventions, path controls.
The raw law includes ＊ at T=1; the sampled law uses temp=.85 after masking ＊.
All dX are ablated minus stock; KLs are KL(stock || ablated), in bits."""
from est import *
from collections import defaultdict
import explore


def calibration(ids):
    h=th.cat([Page(row).out for row in ids.split(B)])
    mu=h.mean((0,1)); n=th.bincount(ids.flatten(),minlength=V)
    byword=th.zeros(V,D).index_add_(0,ids.flatten(),h.flatten(0,1))/n[:,None].clamp(min=1)
    byword[n==0]=mu
    return mu,byword,n

def local(g,r,t,h):
    # Isolated H10 write intervention. Keys at older positions stay stock; the own
    # half of the current key and the full pointer query change with the final state.
    ids=g.ids[r]; i=th.arange(len(r)); x=g.x[r,t]+(g.other[r,t]+h)
    e=rms(x+mlp(x,1)); v=e@m.unembed.T+w['bias'][t]
    k=keys(g.e,P)[r]; k[i,t,64:]=lin(e,P,'k')[:,64:]
    s=((k@lin(e,P,'q').unsqueeze(2)).squeeze(2)/R+w['position.2'][t,:T]).masked_fill(TIME>t[:,None],-INF)
    joint=th.cat((v,s),-1).softmax(-1)
    p=joint[:,:V].scatter_add(-1,ids,joint[:,V:]); return draw(p.log())

def routing(g,stock,prev,own,contact,j,sep):
    r,t=contact.nonzero(as_tuple=True); j=j[r,t]; i=th.arange(len(r))
    a=g.a[r,t]; p=stock[r,t]; z=g.s[r,t]; b=prev[r,t]; c=own[r,t]; v=g.v[r]
    def read(aa): return local(g,r,t,lin((aa[:,None,:]@v)[:,0],A,'o'))
    err=float((p-read(a)).abs().max()); real=a[i,j]
    base=w['position.0'][t,:T].masked_fill(TIME>t[:,None],-INF).softmax(-1)
    swapped=z.clone(); d=b[i,j+1]-b[i,j]; swapped[i,j]+=d; swapped[i,j+1]-=d
    metrics={'t':t,'len':t-j,'sep':sep[r,t],'a_first':real,'a_second':a[i,j+1],
             'a_last':a[i,t-1],'a_before':a[i,j-1],'pos_first':base[i,j],
             'pr_stock':p[:,OPEN], 'z_prev_first':b[i,j], 'z_prev_second':b[i,j+1],
             'z_own_first':c[i,j], 'z_own_second':c[i,j+1]}
    for label,sc in [('noPrev',z-b),('noOwn',z-c),('swapPrev',swapped),('cutFirst',z.scatter(1,j[:,None],-INF)),('cutSecond',z.scatter(1,(j+1)[:,None],-INF)),('cutLast',z.scatter(1,(t-1)[:,None],-INF))]:
        alt=sc.softmax(-1); q=read(alt)
        metrics['a_'+label]=alt[i,j]; metrics['tv_'+label]=tv(p,q)
        metrics['d~_'+label]=q[:,OPEN]-p[:,OPEN]
    return r,metrics,err

def layer(g,mu,byword):
    p,copy,v,s=g.read(); zero=g.end(0); q,copy0,u,k=g.read(zero)
    ids=g.ids; on=draw(p.log()); off=draw(q.log()); d=off-on
    az=g.a; left,right=g.split_scores(); pos=w['position.0'][:T,:T].masked_fill(FUTURE,-INF)
    a0=pos.softmax(-1).expand_as(az); noleft=(g.s-left).softmax(-1); noright=(g.s-right).softmax(-1)
    sep=th.where(th.isin(ids,SIGNS),TIME,0).cummax(1).values
    sep=F.pad(sep[:,:-1],(1,0)); j=sep+1; length=TIME-j; sepchar=ids.gather(1,sep)
    contact=(ids==DOT)&(length>=3)&(length<=5)
    rr,route,err=routing(g,on,left,right,contact,j,sepchar)
    # KL of token distribution; marginal contributions of vocabulary and pointer score blocks.
    h={'zero':kl(p,q),'vocabOnly':kl(p,join(u,s,ids)[0]),'pointerOnly':kl(p,join(v,k,ids)[0]),
       'pointerOff':kl(v.softmax(-1),u.softmax(-1)), 'tvZero':tv(on,off), 'tvRaw':tv(p,q),
       'flip':(on.argmax(-1)!=off.argmax(-1)).double(),'deltaBits':entropy(q)-entropy(p),
       'budget':copy.sum(-1),'dBudget':copy0.sum(-1)-copy.sum(-1)}
    h['shVoc']=.5*(h['vocabOnly']+h['zero']-h['pointerOnly']); h['shPtr']=h['zero']-h['shVoc']
    # Exact chain rule on the UNMERGED categorical variable [vocab item, pointer index].
    def positive_kl(p0,p1): # zeros are exactly the common future mask
        return (p0*(p0.clamp_min(1e-300).log()-p1.clamp_min(1e-300).log())).sum(-1)/LN2
    b,c=h['budget'],copy0.sum(-1)
    h['gate']=kl(th.stack([b,1-b],-1),th.stack([c,1-c],-1))
    h['jVocab']=(1-b)*h['pointerOff']; h['jWhere']=b*positive_kl(s.softmax(-1),k.softmax(-1))
    h['joint']=positive_kl(th.cat((v,s),-1).softmax(-1),th.cat((u,k),-1).softmax(-1))
    err=max(err,float((h['joint']-h['gate']-h['jVocab']-h['jWhere']).abs().max()),float((h['zero']-h['joint']).max()))
    # Secondary downstream path controls. Keep the MLP branch stock while changing
    # the direct head write (and vice versa); raw scores always recomputed.
    e1=g.end(0,fixed_ff=g.ff); e2=g.end(fixed_ff=mlp(g.x+g.other,1))
    def metric(e): return kl(p,g.read(e)[0])
    h['directOnly']=metric(e1); h['mlpOnly']=metric(e2)
    h['shDirect']=.5*(h['directOnly']+h['zero']-h['mlpOnly'])
    # Pointer query versus key alteration, holding vocabulary scores fixed here.
    for name,qu,ke in (('pointerQ',zero,g.e),('pointerK',g.e,zero)):
        ss=((lin(qu,P,'q')@keys(ke,P).transpose(1,2))/R+w['position.2'][:T,:T]).masked_fill(FUTURE,-INF)
        h[name]=kl(p,join(v,ss,ids)[0])
    h['grandMean']=metric(g.end(mu)); h['queryMean']=metric(g.end(byword[ids]))
    h['L1H1zero']=metric(g.end(other=0)); h['bothZero']=metric(g.end(0,0))
    h['crossKL']=h['bothZero']-h['L1H1zero']-h['zero']
    for name,a in [('positionOnly',a0),('noShift',noleft),('noOwn',noright)]: h[name]=metric(g.end(g.write(a)))
    for name,mask in [('cutLag1',DELTA==1),('cutLag2',DELTA==2),('cutLag3-5',(DELTA>=3)&(DELTA<=5)),('cutLag6+',DELTA>=6)]:
        a=g.s.masked_fill(mask,-INF).softmax(-1); h[name]=metric(g.end(g.write(a)))
    h['lag0']=az.diagonal(dim1=-2,dim2=-1)
    for name,lo_,hi_ in [('lag1',1,1),('lag2',2,2),('lag3-5',3,5),('lag6-10',6,10),('lag11+',11,T)]:
        h[name]=(az*((DELTA>=lo_)&(DELTA<=hi_))).sum(-1)
    h['attnBits']=entropy(az); h['attnPeak']=az.amax(-1)
    h['length']=length; h['starts']=((~th.isin(ids,SIGNS))&th.isin(ids.roll(1,1),SIGNS)).double()
    h['toStarts']=(az@h['starts'][:,:,None]).squeeze(-1); h['posStarts']=(a0@h['starts'][:,:,None]).squeeze(-1)
    h['toCurrStart']=az.gather(2,j.unsqueeze(-1)).squeeze(-1)*(length>=1)
    h['toRepeats']=(az*(ids[:,:,None]==ids[:,None,:])*(DELTA>0)).sum(-1)
    h['dL2out']=g.out.norm(dim=-1); h['residL2']=g.x.norm(dim=-1)
    for i in [OPEN,DOT,AI,NI,ME,NL,COMMA]:
        h['p'+ch(i)]=on[...,i]; h['d'+ch(i)]=d[...,i]; h['abs'+ch(i)]=d[...,i].abs()
    # Has the candidate bigram (current,next) occurred by now? exclude t as source.
    before=(ids[:,:,None]==ids[:,None,:]) & (DELTA>0)
    repeated=th.zeros_like(d).scatter_add_(-1,ids.roll(-1,1)[:,None,:].expand_as(before),before.double())>0
    h['pRepeat']=(on*repeated).sum(-1); h['dRepeat']=(d*repeated).sum(-1)
    h['dSigns']=d[...,SIGNS].sum(-1); h['signTV']=d[...,SIGNS].abs().sum(-1)*.5
    return h,rr,route,err,on,d,az,a0

LAGS=['lag0','lag1','lag2','lag3-5','lag6-10','lag11+']

def route_report(W,X):
    print('\nH2: 。 after 3–5 non-mark chars; all patches only at this query. Ordinary draw law, raw attention weights.')
    print('eligible',len(W),'sites in',len(W.unique()),'poems')
    z=siteavg(th.stack([x.double() for x in X.values()],-1),W).T
    v=dict(zip(X,z)); table('observed and patched, all eligible', {k:x for k,x in v.items() if k not in ['sep','t','len']})
    a,b,c=v['a_first']-v['pos_first'],v['a_first']-v['a_noPrev'],v['tv_cutFirst']-v['tv_cutSecond']
    table('H2 registered contrasts',{'first - position':a,'first - no shifted':b,'cut first TV - cut second TV':c})
    pass2=bool(a[0]>=.10 and b[0]>=.05 and lo(a)>0 and lo(b)>0 and lo(c)>0)
    print('H2 >=0.10 and >=0.05 and first cut larger, lower bounds positive:',pass2)
    cols=['a_first','a_second','a_last','pos_first','a_noPrev','a_noOwn','a_swapPrev','tv_cutFirst','tv_cutSecond','tv_cutLast','d~_cutFirst','d~_cutSecond']
    print('cuts:',*cols)
    for name,mask in [('len'+str(l),X['len']==l) for l in (3,4,5)]+[('after'+ch(i),X['sep']==i) for i in SIGNS]+[('firstHalf',W<N//2),('secondHalf',W>=N//2)]:
        print(name,int(mask.sum()),' '.join(f'{val(X[k][mask]):.5f}' for k in cols))
    return pass2

def context_report(stock,h,counts):
    ids=stock[:,:T]; dot=ids==DOT; lv=love(ids); word=~th.isin(ids,SIGNS)
    age=TIME-th.where(ids==OPEN,TIME,0).cummax(1).values; first=(ids==OPEN).cumsum(1)==1
    cohorts={'all':ids>=0,'t>=20':(TIME>=20).expand_as(ids),'。':dot,'愛你。':lv,'other。':dot&~lv,
             'X你。':dot&~lv&(ids.roll(1,1)==NI),'愛你':(ids==NI)&(ids.roll(1,1)==AI),'nonmark':word,
             'clause-start':h['starts'].bool(),'after。word':word&(ids.roll(1,1)==DOT),'after~word':word&(ids.roll(1,1)==OPEN),
             'after⏎word':word&(ids.roll(1,1)==NL),'first-stanza。':first&dot,'later-stanza。':~first&dot,
             'young。':dot&(age<=5),'late。':dot&(age>=41),'3-5。':dot&(h['length']>=3)&(h['length']<=5),
             '。>=20':dot&(TIME>=20),'non。>=20':~dot&(TIME>=20),'3-5lag。starts':dot&(TIME>=20)&(h['length']>=3)&(h['length']<=5)}
    for i in [OPEN,NL,COMMA,AI,NI,ME]: cohorts[ch(i)]=(ids==i)
    for s in ['我愛','你愛','我愛你。','~愛你。','。愛你。','。我','~我','你我','的名','名字','聽見','月兒','年年']:
        mask=th.ones_like(ids,dtype=th.bool)
        for k,c in enumerate(reversed(s)): mask &= (TIME>=k)&(ids.roll(k,1)==m.id[c])
        cohorts[s]=mask
    # Distinguish which words account for the 3-5 look, rather than only the fraction aimed at starts overall.
    cut=h['lag3-5'][dot&(TIME>=20)].sum()
    def frac(col): return float(h[col][dot&(TIME>=20)].sum()/cut)
    print('\nD06 3–5-back question at 。, t>=20. Shares of that mass on clause-first words, current run first, earlier or other starts:',f"{frac('lag35Start'):.5f} {frac('lag35Curr'):.5f} {frac('lag35Start')-frac('lag35Curr'):.5f}")
    print('1-back vs 3–5-back, reading and changes on stock pages. dP = cut-stock. First ~ includes prompt.')
    cols=LAGS+['toStarts','posStarts','zero','tvZero','p~','d~','abs~','d。','d愛','d你','dRepeat']
    print('cohort n',*cols)
    with open('contexts.tsv','w') as out:
        print('cohort','n',*h.keys(),sep='\t',file=out)
        for name,mask in cohorts.items():
            n=int(mask.sum()); row={k:val(z[mask]) for k,z in h.items()}
            print(name,n,*[f'{row[k]:.5f}' for k in cols]); print(name,n,*[f'{v:.10g}' for v in row.values()],sep='\t',file=out)
    table('paired changes on identical stock pages: mixed probabilities',{
        'd~ | 。':avg(h['d~'],dot),'absolute d~ | 。':avg(h['abs~'],dot),'d~ | 愛你。':avg(h['d~'],lv),'d~ | other 。':avg(h['d~'],dot&~lv),
        'd~ love minus others':avg(h['d~'],lv)-avg(h['d~'],dot&~lv),'d~ | X你。':avg(h['d~'],cohorts['X你。']),
        'd你 | 愛':avg(h['d你'],ids==AI),'d你 | 我愛':avg(h['d你'],cohorts['我愛']),'d你 | 你愛':avg(h['d你'],cohorts['你愛']),
        'd愛 | 我':avg(h['d愛'],ids==ME),'d。 | 愛你':avg(h['d。'],cohorts['愛你'])})
    print('early vs late half by poem, KL in bits | token mean/zero | vocabulary share')
    for part in (slice(0,N//2),slice(N//2,None)):
        a=val(h['zero'][part]); print(f"{a:.5f} {val(h['queryMean'][part])/a:.5f} {val(h['shVoc'][part])/a:.5f}")
    print('TV cost by most affected individual input bigram (>=300 observations, selection on first half, held-out second)')
    pairs=ids[:,:-1]*V+ids[:,1:]; cell=[]
    for part in (slice(0,N//2),slice(N//2,None)):
        index=pairs[part].flatten(); n=th.bincount(index,minlength=V*V)
        z=th.stack([h[k][part,1:] for k in ['tvZero','zero','d~','d。','d愛','d你','lag1','lag3-5']],-1)
        y=th.zeros(V*V,z.size(-1)).index_add_(0,index,z.flatten(0,1))/n[:,None].clamp(min=1)
        cell.append((n,y))
    n,y=cell[0]; n1,y1=cell[1]
    print('pair n0 TV0 n1 TV1 KL1 d~1 d。1 d愛1 d你1 lag1 lag3-5')
    for i in y[:,0].masked_fill(n<300,-INF).argsort(descending=True)[:12].tolist():
        if n[i]>=300: print(ch(i//V)+ch(i%V),int(n[i]),f'{y[i,0]:.5f}',int(n1[i]),*[f'{v:.5f}' for v in y1[i]])
    # One site illustrating the distribution change, selected by highest TV on held-out pages.
    ix=int(h['tvZero'][N//2:].argmax()); i,t=N//2+ix//T,ix%T; g=Page(ids[i:i+1]);
    p=draw(g.read()[0].log())[0,t]; q=draw(g.read(g.end(0))[0].log())[0,t]
    print('HIGHEST held-out TV prefix (not typical):',FIRST+i,'t',t,'prefix',show(m.decode(ids[i,:t+1].tolist())),f'TV {tv(p,q):.5f}')
    print('attention',*[f'{j}:{ch(ids[i,j])}={g.a[0,t,j]:.5f}' for j in g.a[0,t].argsort(descending=True)[:min(t+1,6)].tolist()]); print('largest shifts stock>cut',*[f'{ch(j)}:{p[j]:.5f}>{q[j]:.5f}' for j in (p-q).abs().argsort(descending=True)[:6].tolist()])


def lexical_report(stock,cut,h,ag,counts):
    ids=stock[:,:T]; n=th.bincount(ids.flatten(),minlength=V); den=n.clamp(min=1)[:,None]
    def rank(z,k=5,reverse=True): return ','.join(f'{ch(i)}:{z[i]:+.6f}' for i in z.argsort(descending=reverse)[:k].tolist())
    hit=ag['read']/den; extra=(ag['read']-ag['pos'])/den; net=ag['d']/den
    name=list(h); means=th.zeros(V,len(h)).index_add_(0,ids.flatten(),th.stack(list(h.values()),-1).flatten(0,1))/den
    print('\nQuery atlas (see atlas.tsv for all 384 IDs). n>=300; read extra vs position-only; top signed draw shifts zero-stock.')
    sel=means[:,name.index('zero')].masked_fill(n<300,-INF).argsort(descending=True)[:10].tolist()
    with open('atlas.tsv','w') as out:
        print('id','query','n','n_calibration',*name,'read_mass','read_excess_over_position','raised_by_cut','lowered_by_cut',sep='\t',file=out)
        for i in range(V):
            if n[i]==0:
                print(i,ch(i),0,int(counts[i]),*['NA']*(len(name)+4),sep='\t',file=out); continue
            print(i,ch(i),int(n[i]),int(counts[i]),*[f'{x:.10g}' for x in means[i]],rank(hit[i]),rank(extra[i]),rank(net[i]),rank(net[i],reverse=False),sep='\t',file=out)
    for i in dict.fromkeys(sel+[DOT,AI,NI,ME,OPEN,NL]):
        if n[i]>=300: print(ch(i),int(n[i]),'KL',f"{means[i,name.index('zero')]:.5f}",'extra',rank(extra[i],3),'up',rank(net[i],3),'down',rank(net[i],3,False))
    print('queries observed',int((n>0).sum()),'unseen',int((n==0).sum()))
    p=ag['p'].sum(0)/(N*T); diff=ag['d'].sum(0)/(N*T); mag=ag['abs'].sum(0)/(N*T)
    a=th.bincount(stock[:,1:].flatten(),minlength=V)/N; b=th.bincount(cut[:,1:].flatten(),minlength=V)/N
    print('Largest absolute movers: avg abs draw shift, signed shift, expected change per 80 fixed steps, free counts/poem stock cut')
    for i in mag.argsort(descending=True)[:16]: print(ch(i),*[f'{x:.6f}' for x in (mag[i],diff[i],diff[i]*T,a[i],b[i])])
    print('TV share for signs ~。，？！⏎␣',f'{mag[SIGNS].sum()/mag.sum():.5f}','TV of population mean / mean TV',f'{diff.abs().sum()/mag.sum():.5f}')
    print('Largest signed shifts per 80 stock page steps up',rank(diff*T,8),'down',rank(diff*T,8,False))
    print('Largest absolute per-step shift flows (query → output): probability mass per 80 steps, absolute then signed')
    for k in ag['abs'].flatten().argsort(descending=True)[:12].tolist():
        i,j=divmod(k,V); print(ch(i)+'→'+ch(j),f"{ag['abs'][i,j]/N:.5f} {ag['d'][i,j]/N:.5f}")
    with open('writes.tsv','w') as out:
        print('id','next','mean_p_stock','d_mean_p','mean_abs_dp','free_stock','free_cut','strongest_query_flows_abs_per_poem','raised_per_poem','lowered_per_poem',sep='\t',file=out)
        for i in range(V):
            print(i,ch(i),*[f'{x:.10g}' for x in [p[i],diff[i],mag[i],a[i],b[i]]],rank(ag['abs'][:,i]/N),rank(ag['d'][:,i]/N),rank(ag['d'][:,i]/N,reverse=False),sep='\t',file=out)


def atlas(stock,cut,cal):
    print('\nH1 CONTEXT. Raw KL(stock||edited) in bits. Cut all steps, recompute pointer including its keys unless labeled. TV uses draw settings unless marked raw.')
    ids=stock[:,:T]; mu,byword,counts=calibration(cal[:,:T]); print('mean calibration',N0,'poems; query fallback sites',int((counts[ids]==0).sum()),'of',ids.numel())
    cases=[]; bank=explore.make_cues(cal[:,:T])
    ag={k:th.zeros(V,V) for k in ('read','pos','p','d','abs')}; Hs=defaultdict(list); Xs=defaultdict(list); who=[]; worst=0.
    for j,row in enumerate(ids.split(B)):
        g=Page(row); h,rr,route,err,on,d,az,a0=layer(g,mu,byword)
        ix,*v=explore.intervene(g,bank); cases.append((ix+j*B,*v))
        worst=max(worst,err); who.append(rr+j*B)
        for k,x in route.items(): Xs[k].append(x)
        df=az*((DELTA>=3)&(DELTA<=5)); h['lag35Start']=(df@h['starts'].unsqueeze(-1)).squeeze(-1)
        h['lag35Curr']=h['toCurrStart']*((h['length']>=3)&(h['length']<=5))
        # Narrow columns taken from the dense laws must not retain their parent buffers.
        for k,x in h.items(): Hs[k].append(x.contiguous())
        for k,x in [('p',on),('d',d),('abs',d.abs())]: ag[k].index_add_(0,row.flatten(),x.flatten(0,1))
        for k,x in [('read',az),('pos',a0)]:
            bysrc=th.zeros_like(on).scatter_add_(-1,row[:,None,:].expand_as(x),x)
            ag[k].index_add_(0,row.flatten(),bysrc.flatten(0,1))
        if j==0 or (j+1)%8==0: print('processed',(j+1)*B,'stock pages',flush=True)
    gate('local no-op, raw chain rule and token KL <= joint KL',worst,1e-9)
    h={k:th.cat(v) for k,v in Hs.items()}; X={k:th.cat(v) for k,v in Xs.items()}
    gate('lag bins sum to one',float((sum(h[v] for v in LAGS)-1).abs().max()))
    gate('TV accounting',abs(float(ag['abs'].sum()/(N*T*2)-h['tvZero'].mean())))
    names=list(h); y=rs(th.stack([z.double().mean(1) for z in h.values()],1)); stats=dict(zip(names,y.T))
    table('All steps, paired 99% intervals; joint, gate, jVocab, jWhere refer to unmerged distribution',stats)
    q=stats['queryMean']/stats['zero']; v=stats['shVoc']/stats['zero']
    table('H1 diagnostic ratios',{'query mean KL / zero KL':q,'grand mean KL / zero KL':stats['grandMean']/stats['zero'],'vocab Shapley share':v,'pointer share':1-v,'direct residual share vs MLP':stats['shDirect']/stats['zero']})
    pass1=bool(lo(q)>.40 and lo(v)>.50)
    print('H1 lower bounds >0.40 and >0.50:',pass1)
    pass2=route_report(th.cat(who),X)
    context_report(stock,h,counts); lexical_report(stock,cut,h,ag,counts)
    explore.outcome(cases)
    return pass1,pass2
