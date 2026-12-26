"""D84-v independent model run. dpy recalc.py. No worker imports or writes."""
import sys
sys.dont_write_bytecode=True
from intake import record,boot,ci,weightcheck,now,table,corpus,lists,load,wd,checksum,src,out
import torch
import time,collections,json,os
import circuit as v
D=torch.float64

def group(rows):
    bylen=collections.defaultdict(list)
    for i,row in enumerate(rows):bylen[len(row[1])].append(i)
    for n,idx in sorted(bylen.items()):
        for lo in range(0,len(idx),32):
            ii=idx[lo:lo+32];yield ii,[rows[k][1] for k in ii]

def stack(data,order):
    restore=torch.tensor(order).argsort()
    return {k:torch.cat(seq)[restore] for k,seq in data.items()}

def rank(q):
    score=q.mean((0,2));ids=sorted(range(len(score)),key=lambda j:(-score[j].item(),j))
    return score,ids

def discovery(rows):
    m=torch.eye(256,dtype=torch.bool);pieces=[];err=[];order=[];gaps=[]
    for ii,text in group(rows):
        window,previous=v.preceding(text);t=v.endpoint(window,'~');c=v.endpoint(window,'。')
        order.extend(ii);gaps.append(t.y-c.y)
        if any(i%24==0 for i in ii):err.extend([v.stockgate(s) for s in [v.endpoint(previous,'。'),c,t]])
        pieces.append(v.paired(t,c,v.simple,m))
    q=torch.cat(pieces)[torch.tensor(order).argsort()]
    score,ids=rank(q);hi=ids[:8];lo=sorted(ids,key=lambda j:(float(score[j]),j))[:8]
    assert max(err)<1e-8
    record(now(),'D47 discovery',len(q),'T-C pp %.4f'%(torch.cat(gaps).mean()*100),'max stock raw/copy/activation error %.3g'%max(err))
    for tag,ls in [('top',hi),('bottom',lo)]:record(tag,[(v.units[j],'%.4f'%(100*score[j])) for j in ls])
    return q,hi,lo

def compare_census(d,r):
    disc,dr=rank(d);prim,pr=rank(r['units']);largest=0;rankdiff=0;n=0
    for row in table('neurons'):
        j=v.units.index(row['unit']);n+=1
        for k,s in [('discovery_',d),('',r['units'])]:
            avg=s[:,j,:].mean(0)*100
            for name,y in zip([k+'loss',k+'rescue',k+'score'],[*avg,avg.mean()]):largest=max(largest,abs(float(y)-float(row[name])))
        for arm in 'TC':
            z=r['act'+arm][:,j]
            for name,y in [('ReLU_'+arm,z.mean()),('firing_'+arm,(z>0).double().mean())]:largest=max(largest,abs(float(y)-float(row[name])))
        rankdiff+=int(dr.index(j)+1!=int(row['discovery_rank']) or pr.index(j)+1!=int(row['primary_rank']))
    record('Full discovery and primary neuron census',n,'units. Max absolute discrepancy vs 6-decimal scores, activation means & firing rates %.9g'%largest,'rank rows differing',rankdiff)
    assert largest<=.500001e-6 and n==256
    assert dr[:8]==pr[:8];record('Held-out top overlap in order 8/8; primary score pp / firing T, C')
    for j in pr[:8]+[pr[-1],215]:record(v.units[j],'%.3f %.6f %.6f'%(100*prim[j],float((r['actT'][:,j]>0).double().mean()),float((r['actC'][:,j]>0).double().mean())))
    assert int((r['actT'][:,132]>0).sum())==0 and all((r['actT'][:,j]>0).all() for j in [86,108])
    record('L1n4 fires on C vs T',int((r['actC'][:,132]>0).sum()),int((r['actT'][:,132]>0).sum()),'of',len(r['actC']))

def ledger_check(mode,results):
    old=table(mode+'-sites');keys=list(old[0])[4:];assert all(k in results for k in keys)
    target=torch.tensor([[float(row[k]) for k in keys] for row in old],dtype=D)
    actual=torch.stack([results[k] for k in keys],1);err=(actual-target).abs();byfield=err.max(dim=0).values
    record('Independent',mode,'complete per-site numeric ledger comparison:',len(old),'rows',len(keys),'fields',err.numel(),'entries max abs %.4g'%err.max(),keys[int(byfield.argmax())])
    assert err.max()<1e-9,[(k,e.item()) for k,e in zip(keys,byfield) if e>1e-9]

def store(buf,k,x):buf[k].append(x)

def run(mode,rows,hi,lo):
    primary=(mode=='primary');order=[];buf=collections.defaultdict(list);err=0.;size=0
    detail=v.recipe(hi,lo,True);transfer=v.recipe(hi,lo,False);masks=v.frozen_groups(hi,lo);eye=torch.eye(256,dtype=torch.bool)
    record(now(),'START',mode,'same-length grouped batches n',len(rows));t0=time.monotonic()
    for ii,text in group(rows):
        window,previous=v.preceding(text);order.extend(ii)
        t=v.endpoint(window,'~');c=v.endpoint(window,'。');swap=v.endpoint(window,'~','。')
        err=max(err,float((swap.y-c.y).abs().max()))
        sites={'T':t,'C':c}
        if primary:sites.update(A=v.endpoint(previous,'。'),N=v.endpoint(window,'\n'))
        if not size or ii[0]%5==0:err=max(err,*(v.stockgate(s) for s in sites.values()))
        for name,s in sites.items():
            for k,x in v.fields(s).items():store(buf,name+'_'+k,x)
            if name=='T':continue
            out=v.contrast(t,s,detail if name=='C' else transfer,name=='C');prefix='' if name=='C' else name+'-'
            for k,pair in out.items():
                store(buf,prefix+k+'_loss',pair[:,0]);store(buf,prefix+k+'_rescue',pair[:,1])
        for k,x in v.allocation(t,c).items():store(buf,k,x)
        for name,s in [('T',t),('C',c)]:
            store(buf,'act'+name,s.act);store(buf,'self'+name,s.alpha[0][:,0,-1]);store(buf,'distribution'+name,s.probs)
        if primary:
            store(buf,'units',v.paired(t,c,v.simple,eye));store(buf,'controls',v.paired(t,c,v.simple,masks))
            err=max(err,float((buf['units'][-1][:,hi[0],0]-buf[v.units[hi[0]]+'_loss'][-1]).abs().max()))
        if not size or (size+len(ii))//300>size//300:record(now(),mode,'recomputed',size+len(ii),'of',len(rows),'elapsed s %.1f'%(time.monotonic()-t0),'max discrepancy vs stock/identity %.3g'%err)
        size+=len(ii)
    assert err<1e-8
    record(now(),mode,'max stock, id or patch identity error %.4g'%err)
    result=stack(buf,order);ledger_check(mode,result);return result

def score(r,key):return (r[key+'_loss']+r[key+'_rescue'])/2

def report(r,hi,lo,natural=False):
    which='natural' if natural else 'primary';n=len(r['T_image']);m=lambda k:float(r[k].mean());gap=m('T_image')-m('C_image')
    record(which,'n',n,'C %.3f%% T %.3f%% T-C %.3f pp'%(100*m('C_image'),100*m('T_image'),100*gap))
    record('L0H0 self-attention T / C %.3f%% %.3f%%'%(100*m('selfT'),100*m('selfC')))
    record('L0H0 hybrid T<-C %.3f%% C<-T %.3f%%'%((m('T_image')-m('L0H0_loss'))*100,(m('C_image')+m('L0H0_rescue'))*100))
    for tag in ['first_', 'last_']:
        record(tag,'input %.3f L0H0 %.3f combined heads %.3f combined MLPs %.3f'%(m(tag+'input')/gap,m(tag+'L0H0')/gap,sum(m(tag+k) for k in v.HEAD)/gap,sum(m(tag+k) for k in ['MLP0','MLP1'])/gap))
    for letter in ('C' if natural else 'CAN'):
        prefix='' if letter=='C' else letter+'-';d=m('T_image')-m(letter+'_image')
        record(which,'T-'+letter,'loss rescue mean (pp) fraction of respective gap')
        keys=v.HEAD+['bothMLP','top8','bottom8']+[v.units[j] for j in hi+[lo[0],215]]
        if letter=='C':keys+=['weights-L0H0','value-L0H0']
        if letter!='N':keys+=['Vself','H-fix8','H-fixMLPs','H-plus8']
        for name in keys:
            k=prefix+name;sc=float(score(r,k).mean())
            record(name,'%+.3f %+.3f %.3f %.3f'%(100*m(k+'_loss'),100*m(k+'_rescue'),100*sc,sc/d))
    if natural:return
    for field in ('image','image-unconditional','image-if-nonperson','image-no-names','other-things','off-image'):
        a,c,t=[m(k+'_'+field)*100 for k in 'ACT'];record('A C T',field,'%.3f%% %.3f%% %.3f%% gap %+.3f pp'%(a,c,t,t-c))
    delta=(r['distributionT']-r['distributionC']).mean(0)*100
    increased=int((delta[v.images]>0).sum());record('Image characters up',increased,'of',int(v.images.sum()),'smallest positive %.9f pp'%delta[v.images&(delta>0)].min());assert increased==47
    record('Recomputed top and bottom group controls')
    for j,key in enumerate(['top8','bottom8']):
        random=r['controls'][:,128*j:128*(j+1)].mean((0,2));obs=score(r,key).mean()
        extreme=int((random>=obs if j==0 else random<=obs).sum());q95=random.quantile(.95)
        record(key,'as extreme %d/128 min %+.3f max %+.3f p95 %+.3f pp'%(extreme,100*random.min(),100*random.max(),100*q95))
        if j==0:beats=obs>q95
    X=torch.stack([r[k+'_image'] for k in 'TCA']+[r['last_input'],score(r,'top8'),r['T_off-image']-r['C_off-image']]+[score(r,h) for h in v.HEAD],dim=1)
    t,c,a,skip,top,off,*heads=boot(X,84098).T;g=t-c
    stats=[t/a,100*g,skip/g,top/g,off/g]+[h/g for h in heads];low=lambda u:float(torch.quantile(u[1:],.025));high=lambda u:float(torch.quantile(u[1:],.975))
    record('Independent fresh model output bootstrap 2000 paired draws: T/A; T-C pp; skip; top8; pointer-off retention; 4 head fractions',*[ci(z) for z in stats]);lines=(src/'output.txt').read_text().splitlines()
    for val,i in zip(stats,[42,31,60,94,43,73,74,75,76]):assert ci(val) in lines[i-1],(i,ci(val))
    bets=[low(t/a)>=1.8 and low(100*g)>=8,low(skip/g)>=.4,all(low(h/g)>-.5 and high(h/g)<.5 for h in heads),low(top/g)>=.15 and m('top8_loss')>0 and m('top8_rescue')>0 and bool(beats)]
    record('Four independent bets',bets,'met %d/4'%sum(bets));assert bets==[True,False,False,True]
    record('PARTIALLY SUPPORTED 2/4. Detail by direction: L0H0 loss/gap %.5f rescue/gap %.5f'%(m('L0H0_loss')/gap,m('L0H0_rescue')/gap))
    # Exploratory path bootstrap sorted as in paths.py, not unsorted as in the main job.
    sorted_ids=sorted(range(n),key=lambda j:int(primary_lengths[j]))
    for letter,ix in [('C',[599,600,601]),('A',[625,626,627])]:
        pref='' if letter=='C' else letter+'-'
        Z=torch.stack([score(r,pref+k) for k in ['L0H0','H-fix8','H-fixMLPs','H-plus8']]+[r['T_image']-r[letter+'_image']],1)[sorted_ids]
        head,fixed,allfix,joint,base=boot(Z,84090).T
        result=[ci(fixed/head),ci(allfix/head),ci(joint/base)];record('Exploratory T-'+letter,'fixed eight / H, fixed MLPs / H, joint/gap',*result)
        for s,k in zip(result,ix):assert s in lines[k-1],(s,k)

if __name__=='__main__':
    torch.set_grad_enabled(False)
    record(now(),'D84-v stage II sources',checksum(wd/'recalc.py'),checksum(wd/'circuit.py'));weightcheck('pre-recalc')
    model=load(threads=1);assert torch.get_num_threads()==1 and model.embed.dtype==D;v.setup(model)
    a,b,i,p,n=lists(*corpus());primary_lengths=[len(s) for j,s,bin in p];assert len(p)==1959 and len(n)==1840
    # Exercise every operation including variable-length transfer and first/last games before spending the budget.
    stub=[p[0][1]]*2;window,prev=v.preceding(stub);t=v.endpoint(window,'~');c=v.endpoint(window,'。')
    assert max(v.stockgate(q) for q in (t,c,v.endpoint(prev,'。')))<1e-9
    f=v.contrast(t,c,v.recipe(list(range(8)),list(range(8,16)),True),True)
    assert (f['L0H0'][0,0]-float(table('primary-sites')[0]['L0H0_loss'])).abs()<1e-9
    assert v.allocation(t,c)['last_input'].numel()==2
    record(now(),'Smoke comparison vs stock, first ledger loss, no-op and Shapley identities PASS')
    d,hi,lo=discovery(a[:512]);pr=run('primary',p,hi,lo);compare_census(d,pr);report(pr,hi,lo);weightcheck('after primary')
    record(now(),'PRIMARY COMPLETE');nat=run('natural',n,hi,lo);report(nat,hi,lo,True)
    weightcheck('post-recalc');record(now(),'STAGE II COMPLETE');print('Stage II PASS',now())
