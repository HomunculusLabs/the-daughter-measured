"""Held-out tests. All stock pages paired in seed order. One read-only pass; no fitting."""
from core import *
from pilot import other,pooltags
from collections import defaultdict

# Bootstrap by cluster index, reusable matrix of counts; ratios use paired resampling of both sums.
class Receipt:
    def __init__(self,n,seed):
        self.n=n; self.vec={}; self.ci={}; self.gen=th.Generator().manual_seed(seed)
    def seal(self,cols,file):
        self.vec={k:th.cat(x).reshape(self.n) for k,x in cols.items()}; keys=list(self.vec)
        m=th.stack([self.vec[k] for k in keys],1).double(); assert th.isfinite(m).all()
        j=th.randint(self.n,(2000,self.n),generator=self.gen)
        B=th.zeros_like(j,dtype=th.float64).scatter_add_(1,j,th.ones_like(j,dtype=th.float64))/self.n
        b=B@m
        self.boot={k:b[:,i] for i,k in enumerate(keys)}
        with open(file,'w') as f:
            print('cluster',*keys,sep='\t',file=f)
            for i,r in enumerate(m.tolist()): print(i,*('%.13g'%x for x in r),sep='\t',file=f)
        print('cluster ledger',file,self.n,len(keys),sha(file))
    def report(self,k,den=None):
        est=self.vec[k].mean(); b=self.boot[k]; name=k
        if den: est=est/self.vec[den].mean(); b=b/self.boot[den]; name=k+'/'+den
        lo,hi=th.quantile(b,th.tensor([.025,.975])).tolist(); self.ci[name]=(est.item(),lo,hi)
        print('%-42s %+.7f [%+.7f, %+.7f]'%(name,est,lo,hi))
        return self.ci[name]

def allsets(m):
    keep,sets=pooltags(m); ix=th.arange(V); gen=th.Generator().manual_seed(730993)
    for start in range(0,V,16):
        inds=th.where(keep&(th.arange(V)>=start)&(th.arange(V)<start+16))[0]
        ix[inds]=inds[th.randperm(len(inds),generator=gen)]
    assert (sets['group'][ix]==sets['perm']).all() and ix.unique().numel()==V
    return keep,{'full':sets['all'],'semantic':sets['group'],'shuffled':sets['all'][ix], 'grammar':sets['grammar'],'sound':sets['rhyme']}

def contags(sub,keep,sets):
    # All signs and unknown have no tags in the supplied matrices. Exclude seen types on BOTH pages.
    seen=th.zeros((*sub.shape,V),dtype=th.float64).scatter_(2,sub[...,None],1).cumsum(1)>0
    ok=(~seen)&(~other(seen))&keep; assert (ok==other(ok)).all()
    diffs=[]
    for label,tags in sets.items():
        assert not tags[~keep].any()
        history=F.pad(tags[sub[:,:-4]].cumsum(1),(0,0,4,0))>0
        has=(history.double()@tags.T)>0
        diffs.append(has.double()-other(has).double())
    return ok,th.stack(diffs,-2)

def confirm(m,tab,data):
    keep,sets=allsets(m); n=len(data); print('D73 CONFIRM held-out n',n,'poems; steps',n*T,'t>=4',n*(T-4),'t>=12',n*(T-12),'pairs',n//2,'bootstrap 2000 draws 95%'); print('tag sets',[(s,x.size(1)) for s,x in sets.items()])
    z=lag(T); old=(z>=4).double(); late=slice(12,None); cells=defaultdict(list); pairs=defaultdict(list); agg=defaultdict(float); word=defaultdict(float); eps=0.
    def acc(k,x,sel=slice(None)): cells[k].append(x[:,sel].mean(1))
    def pair(k,x): pairs[k].append(x[:,late].mean(1).reshape(-1,2).mean(1))
    def perword(k,x):
        if k not in word: word[k]=th.zeros(V,*x.shape[2:])
        word[k].index_add_(0,sub.flatten(),x.flatten(0,1))
    for j,sub in enumerate(data[:,:T].split(16)):
        x0,pr,cu,po,a,w=page(m,sub,tab); write=a@w; aold=a*old; far=aold@w
        b={}; k={}; p,v,c,g=run(m,sub,x0,write,b); r,u,d,h=run(m,sub,x0,0,k)
        assert th.isfinite(p).all() and (r>0).all(); eps=max(eps,checkmax(p.sum(-1)-1),checkmax(r.sum(-1)-1))
        diff=tv(p,r); acc('TV',diff); acc('KL',kl(p,r)); acc('VocabTV',tv(v,u)); acc('CopyContributionL1half',tv(c,d)); acc('stock.copy',g); acc('off.copy',h); acc('dCopy',g-h); acc('abs_dCopy',(g-h).abs()); acc('dH',entropy(p)-entropy(r)); acc('flip',(p.argmax(-1)!=r.argmax(-1)).double()); acc('all.4',diff,slice(4,None)); acc('all.12',diff,late)
        # Exact, symmetric split: P=(1-g)V + C. Vocabulary, gating of V, copy mass by target.
        eps=max(eps,checkmax((1-(g+h)[...,None]/2)*(v-u)+(h-g)[...,None]*(v+u)/2+c-d-(p-r)))
        def cent(y): return y-y.mean(-1,True)
        total=cent((b['x']-k['x'])@m.unembed.T); spec=(total.square()).sum(); agg['total']+=float(spec)
        bn=(b['z'].square().mean(-1,True)+1e-6).rsqrt(); kn=(k['z'].square().mean(-1,True)+1e-6).rsqrt()
        parts={'direct':write*bn,**{key:(b[key]-k[key])*bn for key in ('d0','h0','h1','d1')},'norm':k['z']*(bn-kn)}
        eps=max(eps,checkmax(sum(parts.values())-(b['x']-k['x'])))
        for key,y in parts.items(): agg[key]+=float((cent(y@m.unembed.T)*total).sum())
        # What was read and how well a sparse story fits.
        ap=po.softmax(-1).expand_as(a); ac=(po+cu).softmax(-1); ar=(po+pr).softmax(-1); an=(cu+pr).masked_fill(z<0,-th.inf).softmax(-1)
        for label,t in [('stock',a),('pos',ap),('noPrev',ac),('noCurr',ar),('noPos',an)]:
            acc(label+'.aTV',tv(a,t),slice(4,None)); acc(label+'.winmatch',(a.argmax(-1)==t.argmax(-1)).double(),slice(4,None))
            for lagno in [0,1,2,3]: acc(label+'.lag%d'%lagno,(t*(z==lagno)).sum(-1),slice(4,None))
            acc(label+'.oldmass',(t*old).sum(-1),late)
            for l0,l1 in [(0,1),(1,2),(2,3),(3,4),(4,8),(8,16),(16,32),(32,80)]:
                agg[label+'bin'+str(l0)]+=float((t[:,12:] * ((z>=l0)&(z<l1))[12:]).sum())
        acc('lag1_adv',((a-ap)*(z==1)).sum(-1),slice(4,None))
        for lname,yy in [('dropSelf',a*(z!=0)),('dropLag1',a*(z!=1)),('dropLag2',a*(z!=2)),('noPrev',ac),('noCurr',ar),('noPos',an)]:
            q=run(m,sub,x0,yy@w)[0]; acc(lname+'.TV4',tv(p,q),slice(4,None))
        pp=run(m,sub,x0,ap@w)[0]; fp=run(m,sub,x0,write-far)[0]
        acc('pos.TV4',tv(p,pp),slice(4,None)); acc('pos.TV12',tv(p,pp),late); acc('dropOld.TV12',tv(p,fp),late)
        new=F.normalize(aold@other(w),dim=-1)*far.norm(dim=-1,keepdim=True)
        eps=max(eps,checkmax(new.norm(dim=-1)-far.norm(dim=-1)))
        sp=run(m,sub,x0,write-far+new)[0]; acc('swap.TV12',tv(p,sp),late)
        x=m.embed[sub]; hn=norm(x); al=m._scores(hn,L,0).softmax(-1); far0=(al*old)@((hn@m.W[L+'.v'].T)@m.W[L+'.o'].T)
        cmp=run(m,sub,x0-far0,write)[0]; acc('dropOld.L0H0.TV12',tv(p,cmp),late)
        # Unwritten type choice. Ratio is exactly the same without the pointer.
        ok,tests=contags(sub,keep,sets); tests=tests.contiguous(); qmark=ok.double()
        def scores(y):
            ys=y*qmark; mass=ys.sum(-1); assert (mass>0).all()
            raw=(tests@ys.unsqueeze(-1)).squeeze(-1)
            return raw/mass[...,None],raw,mass
        base,raw,whole=scores(p); eps=max(eps,checkmax(base-scores(v)[0])); pair('eligible',whole)
        for i,key in enumerate(sets):
            pair(key+'.stock',base[:,:,i]); pair(key+'.exclusive',((qmark*p)*tests[:,:,i].abs()).sum(-1)/whole)
        for name,alt in [('off',r),('oldoff',fp),('swap',sp),('oldoff0',cmp),('pos',pp)]:
            score,alt_raw,_=scores(alt); contrast=base-score
            for i,key in enumerate(sets):
                pair(key+'.'+name,contrast[:,:,i]); pair(key+'.raw.'+name,raw[:,:,i]-alt_raw[:,:,i])
            pair('advantage.'+name,contrast[:,:,0]-contrast[:,:,2])
        # A local read of 愛你。 vs other X你。; all 。 interventions applied simultaneously.
        period=sub==m.id['。']; ni=period&(sub.roll(1,1)==m.id['你'])&(th.arange(T)>=2); ai=ni&(sub.roll(2,1)==m.id['愛']); rest=ni&(~ai)
        pred=(pr+cu+po-pr*((z==1)&period[...,None])).softmax(-1)
        routes={'stock':(p,v,g),'off':(r,u,h)}
        for name,yy in [('noCue',pred),('cut1',a*(~((z==1)&period[...,None]))),('cut2',a*(~((z==2)&period[...,None])))]:
            q,uq,_,gq=run(m,sub,x0,yy@w); routes[name]=(q,uq,gq)
        for name,mask in [('ai',ai),('x',rest),('period',period),('le',period&(sub.roll(1,1)==m.id['了']))]:
            def sm(key,arr): cells[name+'.'+key].append((arr*mask).sum(1))
            sm('count',th.ones_like(g)); sm('a1',(a*(z==1)).sum(-1)); sm('cue.a1',(pred*(z==1)).sum(-1)); sm('prevQK1',(pr*(z==1)).sum(-1)); sm('curQK1',(cu*(z==1)).sum(-1))
            for label,(q,uq,gq) in routes.items():
                sm('P.'+label,q[...,0]); sm('V.'+label,uq[...,0]); sm('copy.'+label,gq); sm('gain.'+label,p[...,0]-q[...,0])
        perword('n',th.ones_like(g)); perword('TV',diff); perword('copy',g-h); perword('dP',p-r); perword('dV',v-u); perword('dC',c-d)
        perword('source',th.zeros_like(p).scatter_add_(2,sub[:,None,:].expand(-1,T,-1),a)); perword('lift',th.zeros_like(p).scatter_add_(2,sub[:,None,:].expand(-1,T,-1),a-ap))
        for l in range(4): perword('lag%d'%l,(a*(z==l)).sum(-1))
        if j==0 or (j+1)%12==0: stamp('held-out complete',16*(j+1),'of',n,'max identity err %.3g'%eps)
    print('CONSERVATION max abs (mass, centered-state split, probability split, norm patch, unseen conditional vs vocab)',eps)
    print('actual centered vocab-logit Δ signed projection: BN stock denominator on path differences plus off-z times Δinverse RMS')
    paths=['direct','d0','h0','h1','d1','norm']; print(' '.join('%s:%+.6f'%(name,agg[name]/agg['total']) for name in paths),'sum %.9f'%(sum(agg[k] for k in paths)/agg['total']))
    assert abs(sum(agg[k] for k in paths)/agg['total']-1)<1e-9
    for label in ['stock','pos','noPrev','noCurr','noPos']:
        bins=[agg[label+'bin'+str(l)]/(n*(T-12)) for l in [0,1,2,3,4,8,16,32]]; assert abs(sum(bins)-1)<1e-10
        print('lag bins t>=12',label,'0 1 2 3 4:7 8:15 16:31 32:79',' '.join('%.7f'%v for v in bins))
    report(cells,pairs,n); ledger(word,m,n)

def report(cells,pairs,n):
    s=Receipt(n,730901); t=Receipt(n//2,730902); s.seal(cells,'poems.tsv'); t.seal(pairs,'pairs.tsv')
    print('HOLDOUT poem bootstrap: TV,KLnats, d=stock minus intervention; TV4=t>=4 TV12=t>=12. All other main output metrics at t>=0.')
    for k in cells:
        if k.split('.')[0] not in ('ai','x','period','le'): s.report(k)
    b1=s.report('dropLag1.TV4','all.4')[0]; b2=s.report('dropLag1.TV4','dropLag2.TV4')[0]; d=s.report('dropOld.TV12','all.12')[0]; e=s.report('pos.TV12','all.12')[0]
    A=s.ci['stock.lag1'][0]>=.5 and s.ci['lag1_adv'][0]>=.05; B=b1>=.5 and b2>=2
    print('INITIAL previous-character relay: A',A,'B',B,'bars mass 0.50 advantage 0.05 ratio 0.50 and 2; verdict',('REFUTED','PARTIAL','SUPPORTED')[int(A)+int(B)])
    dist=s.ci['stock.oldmass'][0]>=.55 and d>=.5 and e<.65
    print('HELD-OUT SOFT ECHO: pair bootstrap paired-page contrast; signed mass own-other. Except .stock, .exclusive, eligible: stock MINUS variant. raw=unconditional. .oldoff0=L0H0.')
    for k in pairs:
        if '.raw.' not in k or k.startswith('full.'): t.report(k)
    for key in ['full.off','full.swap','semantic.off','shuffled.swap']:
        x=t.vec[key]; print(key,'positive pairs %d/%d (%.5f) median %+.7f'%((x>0).sum(),len(x),(x>0).double().mean(),x.median()))
    echo=t.ci['full.off'][0]>=.0015 and t.ci['full.off'][1]>0 and t.ci['semantic.off'][1]>0
    swap=t.ci['full.swap'][0]>=.002 and t.ci['full.swap'][1]>0 and t.ci['advantage.swap'][1]>0
    total=sum((dist,echo,swap)); print('OPERATIONAL name distance-weighted page mixer with a soft dictionary echo: distribution',dist,'palette',echo,'transfer',swap,'bars 0.55 0.50 0.65 0.0015 0.0020; verdict',('REFUTED','PARTIAL','PARTIAL','SUPPORTED')[total],'%d/3'%total)
    print('。 routes: ai=愛你。 x=other X你。 le=了。 period=all 。 stock-off/noCue/cut1/cut2. V excludes pointer.')
    for name in ['ai','x','period','le']:
        count=name+'.count'; print(name,'n',int(s.vec[count].sum()))
        for k in cells:
            if k.startswith(name+'.') and k!=count and k!=name+'.gain.stock': s.report(k,count)
    for key in ['gain.off','gain.noCue','gain.cut1','gain.cut2']:
        def delta(store): return store['ai.'+key].mean(-1)/store['ai.count'].mean(-1)-store['x.'+key].mean(-1)/store['x.count'].mean(-1)
        store={k:s.boot[k][:,None] for k in s.boot if k.split('.')[0] in ['ai','x']}; val=delta(s.vec); ci=delta(store).quantile(th.tensor([.025,.975])); print('diff gain ai-x',key,'%+.7f [%+.7f, %+.7f]'%(val,ci[0],ci[1]))

def ledger(word,m,n):
    assert word['n'].sum()==n*T
    for key in ['dP','dV','lift']: checkmax(word[key].sum(-1),1e-7)
    checkmax(word['source'].sum(-1)-word['n'],1e-7)
    filename='vocab.tsv'; fields=['TV','copy','lag0','lag1','lag2','lag3']; ranks=['source','lift','dP','dV','dC']
    with open(filename,'w') as f:
        print('id','query','n',*fields,*ranks,sep='\t',file=f)
        for i,ch in enumerate(m.vocab):
            count=int(word['n'][i]); row=[str(i),show(ch),str(count)]
            if count: row+=['%.7f'%(word[k][i]/count) for k in fields]+[top(m,word[k][i]/count,5) for k in ranks]
            else: row+=['NA']*(len(fields)+len(ranks))
            print(*row,sep='\t',file=f)
            if ch in '。~你我愛月名聽字，年了\n': print('vocab',row[1],count,'TV',row[3],'copy',row[4],'top dP',row[-3])
    print('vocab ledger rows',V,'observed',int((word['n']>0).sum()),sha(filename))

def free(m,data,off):
    def metrics(pages):
        stats=defaultdict(list)
        for row in pages.tolist():
            text=m.decode(row); freq=th.bincount(th.tensor(row[1:]),minlength=V).double()/T
            stats['distinctBigram'].append(len(set(zip(text[1:-1],text[2:])))/(T-1)); stats['tokens'].append(len(set(text[1:]))); stats['Hnats'].append(entropy(freq).item()); stats['tilde'].append(text[1:].count('~')); stats['aiNi'].append(text.count('愛你')); stats['period'].append(text.count('。')); stats['close'].append(text.count('。~'))
        return {k:th.tensor(x,dtype=th.float64) for k,x in stats.items()}
    a=metrics(data); b=metrics(off); print('FREE paired generation stock vs zero L0H1; differences = stock minus zero; repeats exclude prompt')
    s=Receipt(len(data),730905); s.seal({k:[a[k]-b[k]] for k in a},'paired-free.tsv')
    for k in a: print(k,'stock %.6f zero %.6f'%(a[k].mean(),b[k].mean())); s.report(k)
