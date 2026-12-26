"""Priority independent checks: text, X1, rhyme and paired bootstrap on the original draws. Under dpy only."""
import sys
sys.dont_write_bytecode=True
from base import *
from collections import Counter
import math
sys.path.insert(0,str(D15))
from sounds import load_table

def rng(salt=0):return t.Generator().manual_seed(20261225+salt)
def almost(x,y):assert abs(float(x)-float(y))<1.e-8,(x,y)

def counts():
    data={}
    results=[]; totals=[];obs={}
    for name in ('main','off'):
        a,b=[texts(name,k) for k in ('stock','fork')];assert list(a)==list(b)
        old=encode(a.values());new=encode(b.values());dif=old!=new;changed=dif.any(1);p=changed.nonzero().ravel();at=dif[p].long().argmax(1)
        first=Counter(ms.decode(new[p,at].tolist()));ok=sum(first[c] for c in edited)
        print(name,'seeds',min(a),max(a),f'{len(p):,} of {len(a):,} differ; {ok:,} of {len(p):,} first fork winners edited; violations',set(first)-edited,'by character',first)
        assert ok==len(p);results.extend([len(p),ok]); data[name]=[old,new]
        if name=='off':continue
        for arm,x in zip(('stock','fork'),(old,new)):
            totals.append(t.bincount(x[:,1:].ravel(),minlength=len(V)))
            for c in ('貓','妹'):
                per=(x[:,1:]==I[c]).sum(1); print(arm,c,int(per.sum()),'in',int((per>0).sum()),'poems; max',int(per.max()))
            assert int((x==I['貓']).any(1).sum())==ref['edit']['cats'][arm]
        obs={V[k]:[int(total[k]) for total in totals] for k in edit};assert obs==ref['edit']['counts']
        print('Edited up',sum(x<y for x,y in obs.values()),'of',len(obs),'妹 rate ratio %.2f'%(obs['妹'][1]/obs['妹'][0]))
        base,newc=[int(z[inline].sum()) for z in totals];print('Pooled controls',len(inline),base,newc,'ratio %.4f'%(newc/base));almost(newc/base,ref['edit']['inline'][2])
        prob=248/40000; mean=prob*len(old); z=1.96*math.sqrt(mean*(1-prob));print('D68 rate 248/40,000: plug-in normal band %.0f to %.0f, mean %.0f'%(mean-z,mean+z,mean))
    assert ref['partings']==results
    return data

def X1():
    counts=(W['bias'][0].exp()*design['fit']['total']/len(V)).round()-1
    new=(mf.W['bias'][0].exp()*design['fit']['total']/len(V)).round()-1
    assert all(int(counts[e['id']])==e['read'] and int(new[e['id']])==e['place'] for e in design['edit'])
    print('Bias readback verified across all D68 edits; 妹',int(counts[I['妹']]),'->',int(new[I['妹']]))
    eid=t.tensor([e['id'] for e in design['edit']]); inp=W['input.word'].T; out=W['output.word'].T
    norm=inp.square().sum(1).log()/2; feat=t.column_stack([inp,out,norm,out.square().sum(1).log()/2])
    xi=t.tensor(inline);x=(counts+1).log(); controls=x[xi]; perm=t.randperm(len(xi),generator=rng())
    def ridge(train,test,reg):
        y=x[train]; mean=feat[train].mean(0);std=feat[train].std(0)
        U,d,Vh=t.linalg.svd((feat[train]-mean)/std,full_matrices=False)
        return ((feat[test]-mean)/std@Vh.T)@((d[:,None]/(d[:,None]**2+reg))*(U.T@(y-y.mean()))[:,None])+y.mean()
    regs=10.**(t.arange(-2,11).double()/2); preds=t.empty((len(xi),len(regs)))
    for k in range(10):
        tr=xi[perm[t.arange(len(xi))%10!=k]]; ev=perm[k::10];preds[ev]=ridge(tr,xi[ev],regs)
    err=(preds-controls[:,None]).square().mean(0);best=int(err.argmin());print('B penalty %.3g rmse %.3f'%(regs[best],err[best].sqrt()))
    v=t.zeros(len(V));v[xi]=preds[:,best];v[eid]=ridge(xi,eid,regs[best:best+1]).flatten()
    use=counts[eid]>0;seen=t.isin(eid,t.tensor([I['妹'],I['兮']]))
    X=t.stack([x[eid],(new[eid]+1).log()]); trans=lambda z:t.stack([z*z,z,t.ones_like(z)],-1)
    for key,target in [('A',norm),('B',v)]:
        Q,R=t.linalg.qr(trans(controls)); par=t.linalg.solve_triangular(R,Q.T@target[xi,None],upper=True).ravel()
        fit=trans(X)@par; residual=target[xi]-trans(controls)@par; noise=residual.square().sum()/(len(xi)-3)
        def contrib(y):return (y-fit.mean(0))*(fit[1]-fit[0])/noise
        score=contrib(target[eid]); print('meter',key,'sd %.3f'%noise.sqrt())
        for name,k in [('the 14',use),('known',seen),('the 12 whose length I had not seen',use&~seen)]:
            l=float(score[k].sum());ratio=math.exp(abs(l));print(key,name,'log alphabet/table %.8f =>'%l,f'{ratio:.3g} : 1 ({ratio:.1f} : 1)','table' if l<0 else 'alphabet');
            if name!='known':almost(l,ref['X1'][key][name][0])
        g=rng(70);sets=[]
        for j in range(2):
            nearby=(X[j,:,None]-controls).abs().argsort(stable=True)[:,:20]
            draws=t.randint(20,(10000,len(eid)),generator=g)
            shifts=residual[nearby.gather(1,draws.T).T]; sets.append(contrib(fit[j]+shifts)[:,use].sum(1))
        lower=sets[0].sort().values;auc=t.searchsorted(lower,sets[1]).double().mean()/len(lower)
        print('simulated AUC',key,'%.4f'%auc,'decision-set lower tail under table %.3f'%((lower<=score[use].sum()).double().mean()))
        almost(auc,ref['X1'][key]['auc'])
        if key=='A':
            for mask in [seen,use&~seen]:
                near=(X[0,mask,None]-controls).abs().argsort(stable=True)[:,:20]
                draws=t.randint(20,(20000,int(mask.sum())),generator=rng(71))
                shifts=residual[near.gather(1,draws.T).T]
                sums=((shifts-(fit[1,mask]-fit[0,mask])/2)*(fit[1,mask]-fit[0,mask])/noise).sum(1)
                print('Posthoc P1 table tail for',int(mask.sum()),'chars %.1f%%'%(100*(sums<=score[mask].sum()).double().mean()))
                if int(mask.sum())==2:
                    # Exact support of the two independent residual draws, conditional on this pair.
                    exact=((t.cartesian_prod(*residual[near])-(fit[1,mask]-fit[0,mask])/2)*(fit[1,mask]-fit[0,mask])/noise).sum(1)
                    print('Conditional empirical support:',int((exact<=score[mask].sum()).sum()),'of',len(exact),'; not a test corrected for prior exposure')

def paircounts(x):
    # Independently split at stanza and sentence boundaries, take first observed orientation per unordered pair.
    rows=[]; n=rep=0;trans=str.maketrans({'，':'',' ':'','＊':''}); lookup={V[c]:i for i,c in enumerate(chars)}
    for r,s in enumerate(x.tolist()):
        found=set()
        for verse in ms.decode(s).translate(trans).split('~'):
            ln=[l[-1] for l in re.split('[。？！\n]',verse) if l]
            for u,v in zip(ln,ln[1:]):
                n+=1
                if u==v:rep+=1;continue
                k=frozenset([u,v]);
                if k not in found:rows.append((r,lookup[u],lookup[v]));found.add(k)
    print('adjacent',n,'equal',rep,'retained',f'{len(rows):,}');return t.tensor(rows).T

def rhyme(x,arm,weights):
    # Trim after last terminator before calling the text splitter (all earlier stanza endings are complete).
    sent=t.tensor([I[c] for c in '。？！\n~']);last=(t.isin(x,sent)*t.arange(x.size(1))).amax(1)
    pages=x.clone(); pages[t.arange(x.size(1))>last[:,None]]=I['~']
    pid,u,v=paircounts(pages); n=len(x); nc=len(chars);r=ref['rhyme'][arm];assert len(u)==r['pairs']
    a=t.bincount(pid*nc+u,minlength=n*nc).reshape(n,nc).double();b=t.bincount(pid*nc+v,minlength=n*nc).reshape(n,nc).double()
    ax=weights@a; bx=weights@b;diag=(ax*bx).sum(1);total=ax.sum(1)
    mapping=[0,1,2,3,3,3,4,5,6,7,7,8,8,9,10,10,10,11,12,3]
    table=load_table();ids=sorted({v['r18'] for v in table.values()}); row=rhy[chars]-96;kind=t.tensor(mapping)[row];group=t.tensor([ids.index(table[V[i]]['r18']) for i in chars])
    print('d1 groups incl fallback',len(row.unique()),'d2 merged',len(kind.unique()),'d3',len(group.unique()));ans={}
    for num,(name,c) in enumerate([('rows',row),('kinds',kind),('classes',group)],1):
        hit=t.bincount(pid[c[u]==c[v]],minlength=n).double();label=t.nn.functional.one_hot(c).double();eq=((ax@label)*(bx@label)).sum(1)
        rate=(weights@hit)/total;chance=(eq-diag)/(total**2-diag);tilt=rate/chance
        ans[f'd{num}']=tilt
        lo,hi=t.quantile(tilt[1:],t.tensor([.025,.975])); print(arm,name,f'{100*rate[0]:.2f}% {100*chance[0]:.2f}% {tilt[0]:.3f} [{lo:.3f}, {hi:.3f}]')
        for k,y in [('rate',100*rate[0]),('chance',100*chance[0]),('tilt',tilt[0]),('lo',lo),('hi',hi)]:almost(y,r[name][k])
        if name=='kinds':
            g=rng(31); lab=t.stack([kind[t.randperm(nc,generator=g)] for _ in range(2000)])
            cts=t.bincount(u*nc+v,minlength=nc**2); nz=cts.nonzero().ravel();hits=[]
            for l in lab.split(100):hits.append((l[:,nz//nc]==l[:,nz%nc]).double()@cts[nz].double())
            def marg(xs):return t.zeros(2000,13).scatter_add_(1,lab,xs[0].expand_as(lab))
            expected=(marg(ax)*marg(bx)).sum(1)-diag[0]; vals=t.cat(hits)*(total[0]**2-diag[0])/total[0]/expected
            lower,upper=t.quantile(vals,t.tensor([.025,.975]));hits=int((vals>=tilt[0]).sum());p=(hits+1)/2001
            print('d2 labels, central 95%% %.3f to %.3f; raw tail %d/2000, plus-one %.4f'%(lower,upper,hits,p))
            almost(lower,r['kinds']['shuffled'][0]);almost(upper,r['kinds']['shuffled'][1]);almost(p,r['kinds']['p'])
    return ans

def bootstrap(n,g):
    return t.vstack([t.ones(n)]+[t.bincount(t.randint(n,(n,),generator=g),minlength=n).double() for _ in range(2000)])
def text_measures(data):
    gen=rng(1); ab=[{},{}]
    for name,n,k in [('off',10000,2),('main',20000,1)]:
        weights=bootstrap(n,gen)
        for j,(x,arm) in enumerate(zip(data[name],('stock','fork'))):
            prev=x[:,:-1];nxt=x[:,1:];pairs=(nxt*384+prev).sort(1).values
            ab[j]['c'+str(k)]=weights@(1+pairs.diff(1,1).ne(0).sum(1)).double()/80/n
            ab[j]['c'+str(k+4)]=weights@((prev==I['愛'])&(nxt==I['你'])).sum(1).double()/n
            if name=='main':ab[j].update(rhyme(x,arm,weights))
        del weights
    validate(*ab)
def validate(a,b):
    for k in a:
        y=ref['table'][k]; vals=b[k]-a[k];lo,hi=t.quantile(vals[1:],t.tensor([.025,.975])); print('independent',k,*[f'{p:.10f}' for p in (a[k][0],b[k][0],vals[0],lo,hi)])
        for field,num in [('stock',a[k][0]),('fork',b[k][0]),('lo',lo),('hi',hi)]:almost(num,y[field])
if __name__=='__main__':
    data=counts();stamp('text counts passed');X1();stamp('X1 passed');text_measures(data);stamp('text stats passed');integrity('end')
    del data
    from slim import main
    stamp('starting targeted replay');main();integrity('end replay');stamp('targeted forward complete')
