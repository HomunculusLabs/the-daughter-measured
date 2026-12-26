"""D77-v: full-sequence rerun including unaccelerated, prefix-rebuilt swaps."""
import sys
sys.dont_write_bytecode=True
from base import *
from collections import defaultdict
K=th.arange(T)[:,None]-th.arange(T)
late=slice(20,None)

def mean(x):return float(x.double().mean())
def current(text):return (text==0).long()*th.arange(T)
def compare(y,x):
    # KL using log-ratios, TV from L1
    return (x*(x/y).log()).sum(-1),(y-x).norm(p=1,dim=-1)/2

def diagnostics(m,pages):
    x=pages[:8,:80];p,g,v,r,c=read(m,x,'stock',True);alt=x.clone();alt[:,31:]=th.roll(alt[:,31:],shifts=2,dims=1)
    for arm in ['plus0','plus1','plus2','rev0','rev1','rev2','stock','zero0','zero1','zero2','noBase','noSlope','L0H0','L1H0','L0H1','L1H1','gate','route']:
        q=edit(m,arm);pe,ge,ve,re,ce=read(q,x,arm,True);future=read(q,alt,arm)[0]
        assert th.equal(pe[:,:31],future[:,:31]);assert all(not ce[k].triu(1).any() for k in ce if '.heads.' in k)
        err=float((p-pe).abs().max());dg=float((g-ge).abs().max());dr=float((r-re).abs().max())
        if arm.startswith('plus'):
            print(f'{arm}: max raw prob {err:.5g} gate {dg:.5g} conditional route {dr:.5g}')
            if arm!='plus2':assert err<1e-9 and dg<1e-9
            else:assert dg>.1 and dr<1e-9 and (ge.logit()-g.logit()-3).abs().max()<1e-8
        if arm in ['noBase','gate']:assert dr<1e-9
        if arm=='route':assert dg<1e-9
    print('PASS: legal reversals preserve row histograms; all suffix perturbations & future-cache checks, constant shifts, gate/route invariants.')

def fixed(m,allpages,arms_to_do):
    n=1024;x=allpages[:n,:80];y=allpages[:n,1:];ref=readstats('fixed',n)
    t=th.arange(80);last=current(x).cummax(-1).values; age=t-last
    period=x==m.id['。'];young=period&(last>0)&(age<=5);old=period&(age>=16)
    valid=th.zeros((n,T),dtype=th.bool)
    for j in range(1,T):valid[:,j]=(x[:,:j]==x[:,j,None]).any(-1)
    print('Fixed queries',x.numel(),'poems',n,'routing t=20..79',valid[:,late].numel(),'eligible',int(valid[:,late].sum()),'periods',int(period.sum()),'young 1..5 internal',int(young.sum()),'old >=16 incl prompt',int(old.sum()))
    models={a:edit(m,a) for a in arms_to_do};rows=defaultdict(list)
    for i in range(0,n,16):
        b=slice(i,i+16);ids=x[b]; z=y[b]; trg=z.unsqueeze(-1);last_b=last[b];vld=valid[b,late]; prev=t[None,None,:]<last_b[:,:,None]
        earlier=th.cat([th.full_like(ids[:,:1],-1),ids[:,:-1]],dim=1)
        is_match=earlier[:,None,:]==ids[:,:,None]
        stock=read(m,ids,'stock',True);p0,_,v0,*_=stock;q0=samples(p0); q0draw=q0.gather(2,trg)
        for arm in arms_to_do:
            p,g,v,r,c=stock if arm=='stock' else read(models[arm],ids,arm,True)
            def add(k,vec,mask=None):
                if mask is not None:
                    num=(vec.double()*mask).sum(1); denom=mask.double().sum(1)
                else:num=vec.double().sum(1);denom=th.full_like(num,vec.size(1))
                rows[arm+'.'+k].append(th.stack([num,denom]))
            dkl,dtv=compare(p,p0);vkl,vtv=compare(v,v0);q=samples(p)
            add('KL',dkl); add('TV',dtv);add('vocKL',vkl);add('vocTV',vtv);add('sampleTV',(q-q0).abs().sum(-1)/2)
            add('deltaNLL',(q0draw/q.gather(2,trg)).log().squeeze(-1))
            for key,arr in [('copy',g),('earlyCopy',g[:,:10]),('lateCopy',g[:,20:]),('endCopy',g[:,60:])]:add(key,arr)
            add('close',p[:,:,0],period[b]); add('young',p[:,:,0],young[b]);add('old',p[:,:,0],old[b])
            add('youngLink',th.take_along_dim(c['layers.0.heads.0'],last_b.unsqueeze(2),dim=2).squeeze(2),young[b])
            top=r.argmax(2);matchTop=earlier.gather(1,top)==ids
            add('topMatch',matchTop[:,late],vld);add('matchMass',(r*is_match).sum(-1)[:,late],vld)
            maps={'r':r}
            for h in range(2):
                for l in range(2):maps[f'L{l}H{h}']=c[f'layers.{l}.heads.{h}']
                maps[f'H{h}']=(maps[f'L0H{h}']+maps[f'L1H{h}'])/2
            for head,att in maps.items():
                a=att[:,20:];add(head+'_one',att.diagonal(-1,1,2)[:,19:]);add(head+'_mid',sum(att.diagonal(-j,1,2)[:,20-j:] for j in range(3,11)))
                add(head+'_lag',t[20:]-(a @ t.double()));add(head+'_prev',(a*prev[:,20:]).sum(-1))
        if (i+16)%256==0:tick('fixed '+str(arms_to_do)+' through '+str(i+16))
    errors=[];ans={}
    for name,ls in rows.items():
        arm,key=name.split('.');num,den=th.cat(ls,1);errors.append(tablecheck('fixed',ref,arm,key,num,den));ans[name]=float(num.sum()/den.sum())
    print(f'Fixed: {len(ans)} estimates, per-seed num & den vs submitted; max abs numerator difference {max(errors):.4g}, denominator differences 0')
    headers=['KL TV vocKL vocTV sampleTV deltaNLL','copy earlyCopy lateCopy endCopy r_one r_mid r_lag r_prev topMatch matchMass','close young old youngLink','H0_one H0_mid H0_lag H0_prev H1_one H1_mid H1_lag H1_prev']
    for header in headers:
        print('arm',header)
        for a in arms_to_do:
            line=' '.join([a]+[f'{ans[a+"."+k]:.6f}' for k in header.split()]);print(line);assert line in log,line
    for a in arms_to_do:
        for h in ['L0H0','L1H0','L0H1','L1H1']:
            if a in ['stock','zero0','zero1',h]:
                line=' '.join([a]+[f'{ans[a+"."+h+"_"+k]:.6f}' for k in ['one','mid','lag','prev']]);assert line in log,line
    if 'stock' in arms_to_do:
        print('Independent per-layer one-back at zero0',*(f'{ans["zero0.L"+str(l)+"H0_one"]:.12f}' for l in (0,1)))
    return ans

def swaps(m,allpages):
    # No suffix reuse: every trial is computed from the entire prefix. Drop equal pairs from each lag separately.
    n=512;ids=allpages[:n];ref=readstats('swaps',n);lags=[1,4,16];model={a:edit(m,a) for a in arms[:4]}
    result={};den={k:th.zeros(n,dtype=D) for k in lags}
    tt=list(range(20,71,10)); clean={}; maxerr=0.
    for arm,q in model.items():
        # All unpermuted reference rows in one causal pass per batch; no suffix shortcut.
        for lo in range(0,n,32):
            sl=slice(lo,lo+32);p,_,v,*_=read(q,ids[sl,:71],arm,True)
            for j,arr in enumerate([p,v]):
                if lo==0:clean[arm,j]=th.empty(n,len(tt),384,dtype=D)
                clean[arm,j][sl]=arr[:,tt]
    for ti,t in enumerate(tt):
        for lo in range(0,n,16):
            sl=slice(lo,lo+16);prefix=ids[sl,:t+1];variants=[]
            for k in lags:
                right=t-k; tmp=prefix.clone();tmp[:,right-1:right+1]=prefix[:,right-1:right+1].flip(1);variants.append(tmp)
                den[k][sl]+=(tmp!=prefix).any(1)
            batch=th.cat(variants);out={}
            for arm in arms[:3]:
                cache={};p=model[arm].forward(batch,cache)[:,-1].exp();slots=cache['copy'][:,-1];v=p.scatter_add(1,batch,-slots);out[arm]=(p,v/v.sum(1,keepdim=True))
                if arm=='stock':
                    # The pointer changes nothing upstream. Undo its prior on the unnormalized joint distribution.
                    off=v.scatter_add(1,batch,slots*(-m.W['position.2'][t,:t+1]).exp());off=off/off.sum(1,keepdim=True)
                    out['zero2']=(off,out['stock'][1])
                    if lo==0:
                        check=model['zero2'].forward(batch)[:,-1].exp();maxerr=max(maxerr,float((check-off).abs().max()));assert maxerr<1e-9
            for arm,streams in out.items():
                for j,code in enumerate('pv'):
                    for k,alt in zip(lags,streams[j].chunk(3,0)):
                        ds=(clean[arm,j][sl,ti]-alt).abs().sum(1)/2
                        assert (ds[variants[lags.index(k)].eq(prefix).all(1)]<1e-10).all()
                        key=f'{arm}.{code}{k}';result.setdefault(key,th.zeros(n,dtype=D))[sl]+=ds
        tick('swaps full-prefix t='+str(t))
    print('Swap zero2 reweight vs literal knockout over first batch each t, max_abs',maxerr)
    totals={};mx=0.
    for name,num in result.items():
        arm,key=name.split('.');d=den[int(key[1:])];mx=max(mx,tablecheck('swaps',ref,arm,key,num,d));totals[name]=float(num.sum()/d.sum())
    for k in lags:
        line=f'lag {k}/{k+1}, distinct n={int(den[k].sum())}'; print(line,'per-seed counts',dict(Counter(den[k].int().tolist())));assert line in log
    print('Eligibility differs in poem counts for',int((den[1]!=den[4]).sum()),'seeds at 1/2 vs 4/5;',int((den[4]!=den[16]).sum()),'at 4/5 vs 16/17')
    print('Swaps 512 poems, t=20,30,40,50,60,70. Per-seed numerator max error',mx,'denominator differences 0')
    print('arm p1 p4 p16 v1 v4 v16')
    for a in model:
        line=' '.join([a]+[f'{totals[a+"."+c+str(k)]:.6f}' for c in 'pv' for k in lags]);print(line);assert line in log,line
    return totals

from collections import Counter
if __name__=='__main__':
    with open('paired.log','w',buffering=1) as out,th.inference_mode():
        sys.stdout=out;m=init();x=readpages(m)[0]['stock'];diagnostics(m,x);tick('controls done')
        f=fixed(m,x,arms[:4]);tick('primary fixed complete')
        s=swaps(m,x);tick('swaps complete')
        def atten(a,k):return 1-s[a+'.p'+k]/s['stock.p'+k]
        print('A primary checks',f['stock.H0_one']-f['zero0.H0_one'],atten('zero0','1'),f['zero0.KL']-f['zero1.KL'])
        print('B primary checks',f['stock.H1_mid']-f['zero1.H1_mid'],(atten('zero1','4')-atten('zero1','1'))-(atten('zero0','4')-atten('zero0','1')),f['zero1.KL'])
        print('C fixed checks',*[f['zero2.'+k]-f['stock.'+k] for k in ('lateCopy','r_lag','topMatch')]);checksha();print('PRIMARY PAIRED PASS')
        # Create the primary receipt before spending time on further, non-verdict controls.
        import runpy,contextlib
        def seal():
            out.flush()
            with contextlib.redirect_stdout(sys.stderr):runpy.run_path('seal.py')
        seal()
        extras=['L0H0','L1H0','noBase','noSlope','rev0','rev1','rev2','gate','route','L0H1','L1H1']
        fixed(m,x,extras);checksha();print('ALL PAIRED PASS');seal();tick('done')
