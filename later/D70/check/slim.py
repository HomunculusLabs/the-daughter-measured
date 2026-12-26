"""Priority native replay: reuse activations on identical inputs. Via dpy only."""
import sys
sys.dont_write_bytecode=True
from primary import *
from models import Capture, pointer
from math import log

def bootcheck(d1,d2):
    w=bootstrap(len(d1['can']),rng(1));Z=w.sum(1)
    def collect(d):
        hit,can=d['hits'].double(),d['can'].double();out={'a1':100*(w@hit)/(w@can)}
        for k in ('b1','c3','c4','e2','e3'):
            if k in d:out[k]=w@d[k]/Z
        if 'e4' in d:
            val,idx=d['e4'].sort(descending=True)
            out['e4']=val[(w[:,idx]>0).to(t.uint8).argmax(1)]
        return out
    validate(collect(d1),collect(d2))

def X2(h):
    push=W['output.word'].T@h; count=(W['bias'][0].exp()*57714/len(V)).round()
    used=[j for j in edit if count[j]>1];matrix=t.vander(count.log(),N=3)
    fit=matrix@t.linalg.pinv(matrix[inline])@push[inline]; residual=push-fit
    k=delta[0,used]; frac=residual[used]@k/k.square().sum();se=residual[inline].norm()/(len(inline)-3)**.5/k.norm()
    print('X2 over 32,000 states, 14 characters: share %.2f SE %.2f'%(frac,se));almost(frac,ref['X2']['share']);almost(se,ref['X2']['se'])

def ks(x,y):
    pool=t.cat([x.flatten(),y.flatten()]); order=pool.argsort(); n=x.numel()
    real=t.where(order<n,1,-1).cumsum(0); between=pool[order].diff().nonzero().flatten(); k=between[real[between].abs().argmax()]
    return float(real[k].abs())/n,float(pool[order[k]])

def query(ids,score):
    win=score.argmax(-1);ok=(win>0)&(ids.gather(1,(win-1).clamp_min(0))==ids)
    can=((ids[:,:,None]==ids[:,None,:])&t.ones(80,80,dtype=t.bool).tril(-1)).any(2)
    return {'hits':ok[:,20:].sum(1),'can':can[:,20:].sum(1),'all_hits':ok.sum(1),'all_can':can.sum(1)}

def main():
    a,b=[encode(list(texts('main',arm).values())[:10000])[:,:80].contiguous() for arm in ('stock','fork')]
    offa,offb=[encode(list(texts('off',arm).values()))[:,:80].contiguous() for arm in ('stock','fork')]
    # Recheck the other sampler directly at new seeds as a corruption/method check.
    off=Capture(mf,'off')
    for seed in [70000891,70003043]:
        assert mf.generate('~',80,.85,seed)[:80]==mf.decode(b[seed-70000001].tolist())
        assert off.generate('~',80,.85,seed)[:80]==mf.decode(offb[seed-70000001].tolist())
    assert mf.generate('~',80,.85,20261225).replace('\n','⏎') in (D/'poem.txt').read_text()
    print('fork on/off spot checks; both rituals native replay OK')
    d=[{},{}]; source=[Capture(ms),Capture(mf)]; H=t.zeros(128);factor=delta[0].exp()-1
    def store(arm,ix,k,vals):
        if k not in d[arm]:d[arm][k]=t.zeros((10000,*vals.shape[1:]))
        d[arm][k][ix]=vals.double()
    def entropy(p):return -(p*p.log()).sum(2).mean(1)/log(2)
    diff=(a!=b).any(1); sets=[t.arange(10000),diff.nonzero().ravel()];print('MAIN state replays',list(map(len,sets)))
    for arm,(m,rows) in enumerate(zip(source,[a,b])):
        for cnt,ix in enumerate(sets[arm].split(80)):
            x=rows[ix];cache={};lp=m.forward(x,cache)
            values=query(x,m.score);act=cache['layers.1.mlp'][:,:,125];values.update(e2=act.mean(1),e3=(act>0).double().mean(1)*100,e4=act.amax(1))
            for k,v in values.items():
                store(arm,ix,k,v)
                if not arm:store(1,ix,k,v)
            pc=cache['copy'];B=pc.sum(-1);p=lp.exp()
            store(arm,ix,'B',B);store(arm,ix,'c3',entropy(p))
            if not arm:
                if cnt<5:H+=m.last.sum((0,1))
                # Decompose via vocabulary mass and unnormalized change, independently of the fork forward.
                dx=(p-t.zeros_like(p).scatter_add_(2,x[:,None,:].expand_as(pc),pc))[:,:,edit]*factor[edit];norm=1+dx.sum(2)
                p[:,:,edit]+=dx;store(1,ix,'B',B/norm);store(1,ix,'c3',entropy(p/norm[:,:,None]))
            if cnt%25==24:stamp('MAIN',arm,len(ix)*(cnt+1))
        if not arm:
            X2(H/32000); adj=float(d[1]['B'].mean());almost(adj,ref['table']['b1']['fork_on_stock'])
        z=d[arm];z['b1']=z['B'].mean(1);hits=float(z['hits'].sum());n=float(z['can'].sum());print('stock' if not arm else 'fork','a1 query steps 20..79',int(hits),int(n),'%.2f%%'%(100*hits/n),'including earlier possible matches %.4f%%'%(100*z['all_hits'].sum()/z['all_can'].sum()))
        almost(100*hits/n,ref['table']['a1'][['stock','fork'][arm]])
    bootcheck(*d);stamp('a1/b1/c3/e2/e3/e4 intervals PASS')
    z,k=ks(d[0]['B'],d[1]['B']);z2,_=ks(d[0]['B'][:,1:],d[1]['B'][:,1:]);print('P2 KS',z,'at',k,'without first',z2,'rounded %.4f %.4f'%(z,z2)); almost(z,ref['budget_dist']['ks']);assert round(z2,4)==.0011
    print('b1 bias and pages %.4f %+.4f'%(adj-d[0]['B'].mean(),d[1]['B'].mean()-adj))
    od=(offa!=offb).any(1).nonzero().flatten();print('OFF state replays',len(offa),len(od))
    for arm,(mod,rows,ixs) in enumerate(zip((ms,mf),(offa,offb),(t.arange(len(offa)),od))):
        m=Capture(mod,'off')
        for cnt,ix in enumerate(ixs.split(80)):
            lp=m.forward(rows[ix]); store(arm,ix,'c4',-(lp.exp()*lp).sum(2).mean(1)/log(2))
            if not arm:
                l=lp+delta[0]; p=l.softmax(-1);store(1,ix,'c4',entropy(p))
            if cnt%25==24:stamp('OFF',arm,len(ix)*(cnt+1))
    diff=float((d[1]['c4']-d[0]['c4']).mean());print('c4 difference %+.5f bits, %.0f%% of 0.057'%(diff,100*diff/.057));bootcheck(*d);stamp('c4 PASS')
    pages=texts('anchor'); m=source[0];vals={};g=rng(72)
    for name,begin,n in [('D63',50001,400),('D15',1,400),('D16',2001,1000),('D18',180001,1000),('D25',2500001,2000),('D51',5100001,4000),('MAIN',None,10000)]:
        if begin is not None:
            H=[];N=[]
            for ids in encode(pages[j] for j in range(begin,begin+n))[:,:80].split(80):
                m.forward(ids);hits=pointer(ids,m.score);H.append(hits['hits']);N.append(hits['can'])
            h=t.cat(H).double();nq=t.cat(N).double()
        else:h=d[0]['hits'];nq=d[0]['can']
        w=bootstrap(n,g); rate=100*(w@h)/(w@nq);lo,hi=t.quantile(rate[1:],t.tensor([.025,.975]));vals[name]=float(rate[0]);print('P3',name,f'{rate[0]:.2f}% [{lo:.2f},{hi:.2f}]')
        if name=='D63':assert [round(float(x),2) for x in (rate[0],lo,hi)]==[81.21,80.43,81.97]
        del w
    fresh=[v for k,v in vals.items() if k not in ('D63','MAIN')];print('P3 fresh span %.2f to %.2f'%(min(fresh),max(fresh)))
if __name__=='__main__':
    main();integrity('end');stamp('targeted forward complete')
