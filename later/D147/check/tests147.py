"""Independent statistics on fresh direct forwards; imported by replay.py."""
import torch as t

def examine(x,details,first,m,out):
    ks,raw,dist,counter,keep,_=details
    modes=['ON','OFF'];actual=x['first','次']; use1=t.tensor([p[-1]=='一' for i,p,y in first]); idx={m.vocab[i]:j for j,i in enumerate(keep.nonzero().flatten().tolist())}; year=idx['年'];stop=idx['。']; n=len(first)
    print('D147 independent decisions. Intervals paired by poem, pointwise 95% percentile; 3999 for replay; independent sensitivity 5000. Placement normalization held fixed.')
    draws={}
    def interval(col,extra=False):
        # Gather values directly, average sampled rows, no weight matrix.
        l=len(col);key=(l,extra)
        if key not in draws:
            g=t.Generator().manual_seed((812791 if extra else 14799)+l)
            draws[key]=t.randint(l,(5000 if extra else 3999,l),generator=g)
        reps=col[draws[key]].mean(1)
        return [float(col.mean()),*t.quantile(reps,t.tensor([.025,.975])).tolist()]
    def ci(v):return '%+.5f [%+.5f,%+.5f]'%tuple(v)
    def pct(x):return '%.2f%%'%(100*float(x))
    def number(x):return '%.5f'%float(x)
    def signed(x):return '%+.5f'%float(x)
    def on_line(prefix,*tokens):
        matches=[line for line in out.splitlines() if line.startswith(prefix) and all(tkn in line for tkn in tokens)]
        assert len(matches)==1,(prefix,tokens,matches)
    def is_broad(d):return all(v[0]>.1 and v[1]>0 for v in d)
    A=None; B=[]; C=[]; broad=[]
    for h,mode in enumerate(modes):
        print('---',mode,'---')
        def one(k):return actual[k][:,h]
        def share(bench):return bench['D'][:,h].mean()/bench['cardKL'][:,h].mean()
        dd={}
        for key,abbr in [('placement','P'),('card-cat','H'),('add-card','A'),('add-cat','Net'),('add-real','vsReal'),('add-swap','vsSwap'),('G','G'),('D','D'),('cardKL','K')]:
            v=one(key);dd[key]=interval(v);print('first 次',mode,abbr,key,ci(dd[key]),'independent',ci(interval(v,True)),'SE %.5f'%float(v.std()/n**.5))
            on_line('FIRST 次 all '+mode+' n='+str(n)+' ',abbr+'='+ci(dd[key]))
        table=[number(one(k).mean()) for k in ('catKL','cardKL','addKL')]+[pct(share(actual))]
        print('cat / card / add KL; fraction removed',*table)
        on_line('FIRST 次 all '+mode,*table)
        for title,mask in [('一',use1),('not一',~use1)]:
            vals=[ci(interval(one(k)[mask])) for k in ('card-cat','add-card')];print(title,mode,int(mask.sum()),'H and add',*vals)
            on_line('FIRST 次 '+title+' '+mode,'n='+str(int(mask.sum())),*vals)
        if mode=='ON':A=dd['placement'][1]>0 and dd['card-cat'][2]<0 and dd['G'][1]>0
        B.append(dd['add-card'][0]>.25 and dd['add-card'][1]>0 and dd['add-cat'][0]>0 and share(actual)>=.75)
        print('B requirements mean gain >0.25, lower >0, net >0, removed >=75%',B[-1])
        # KL and observed log means for all designated variants. Compare both
        # separately and jointly. A benchmark must be worse, not tied.
        gl=lambda k:raw[k][:,h]-raw['card'][:,h]
        km=lambda k:ks[k][:,h].mean()
        wins=[]; null_pass=0; null_test=0
        for label,arms in [('scale',['scale']),('borrow',['b'+d for d in '片句遍個']),('rotation',[f'r{j:02}' for j in range(39)])]:
            kd=t.stack([km(k) for k in arms]);lg=t.stack([gl(k).mean() for k in arms]);kb=km('add')<kd;hb=gl('add').mean()>lg
            votes=[str(int(s.sum()))+'/'+str(len(s)) for s in (kb,hb,kb&hb)]
            wins.append(all(int(z.sum())>=(38 if label=='rotation' else len(arms)) for z in [kb,hb]))
            print('controls',mode,label,'KL, H, both beaten',*votes,'mean KL, best KL, mean Hgain, best Hgain',number(kd.mean()),number(kd.min()),signed(lg.mean()),signed(lg.max()))
            on_line('CONTROL 次 '+mode+' '+label,'beatenKL '+votes[0],'beatenLog '+votes[1],'beatenBoth '+votes[2],number(kd.mean()),number(kd.min()),signed(lg.mean()),signed(lg.max()))
            best=arms[int(lg.argmax())];closest=arms[int(kd.argmin())]
            print('diagnostic add margin over strongest mean challenger, pointwise',best,ci(interval(gl('add')-gl(best),True)),closest,ci(interval(ks[closest][:,h]-ks['add'][:,h],True)))
            null_test+=len(arms);null_pass+=int(((kd<=km('card')*.25)&(lg>.25)&(lg+one('card-cat').mean()>0)).sum())
        print('sensitivity: alternative arms clearing even B mean cutoffs (ignoring CI)',null_pass,'of',null_test)
        group=x['一','次'];other=t.stack([x['一',d]['cardKL'][:,h] for d in '片句遍個']).mean(0);contrast=interval(group['cardKL'][:,h]-other)
        print('matched 一',mode,'n',len(other),'K vs control mean',number(contrast[0]+other.mean()),number(other.mean()),'difference',ci(contrast),'D/K',pct(share(group)))
        on_line('PAIR '+mode+' 一 ','controlK '+number(other.mean()),'次-minus-controlK '+ci(contrast))
        C.append(all(wins) and contrast[1]>0 and share(group)>=.75)
        for label in ['random',*'一兩三每幾的']:
            for d in '次片句遍個':
                panel=x[label,d];vals=[number(panel[k][:,h].mean()) for k in ('catKL','cardKL','addKL')]+[signed(panel[k][:,h].mean()) for k in ('G','D')]+[pct(share(panel))]
                on_line('PANEL '+mode+' '+label+' '+d+' ',str(len(panel['G'])),*vals)
                if d=='次' or label=='一':print('panel',mode,label,d,len(panel['G']),*vals)
        for what in ['G','D']:
            get=lambda q:x[q,'次'][what][:,h]
            a=get('一');b=(get('兩')+get('三'))*.5;r=get('random')
            it=[interval(z) for z in (a,b,r,a-b)];decision=is_broad(it[:3]);broad.append(decision)
            print('scope',mode,what,'broad (>0.10, positive lower)',decision,'一 other random Δ',*map(ci,it))
            on_line('SCOPE '+mode+' '+what+' ','BROAD',*map(ci,it))
            print('independent resampling for random',ci(interval(r,True)))
        for key,ab in [('real','real'),('cat','cat'),('card','card'),('add','add'),('swap','swap'),('half','half'),('ownOnly','alone'),('scale','scale'),('remove58','no58'),('remove59','no59'),('remove58add','no58add'),('remove59add','no59add')]+[('b'+ch,'borrow'+ch) for ch in '片句遍個']:
            values=[number(km(key)),signed(raw[key][:,h].mean()),signed(gl(key).mean()),pct(counter[key][:,h].mean())]
            print('arm',mode,key,'KL logp gain row59',*values)
            # Signed zero for exact identity carries no information.
            on_line('ARM 次 '+mode+' '+ab+' ',*values[1:])
            if key!='swap':on_line('ARM 次 '+mode+' '+ab+' ','KL '+values[0])
        for token,j,side in [('年',year,'excess'),('。',stop,'missing')]:
            odds=[pct(dist[k][:,h,j].mean()) for k in ('real','cat','card','add')]
            print('conditional mean',mode,token,'real cat card add',*odds)
            on_line('SHIFT '+mode+' '+side+' '+token+' ',' '.join(odds))
        print('diagnostic: among natural 一, # conditional top choices real 。 / card 年 / add 。, not a universal statement',*[int((dist[k][use1,h].argmax(1)==j).sum()) for k,j in [('real',stop),('card',year),('add',stop)]])
        hurt=one('card-cat')<0
        counts=[str(int(q.sum())) for q in (hurt,hurt&(one('add-card')>0),hurt&(one('add-cat')>=0))]
        print('post hoc',mode,'hurt/add helped/restored',*counts);on_line('EXTRA '+mode+' of ',*counts)
        # Coarse events plus complement KL, conditional vs weighted.
        rest=t.ones(len(idx),dtype=t.bool);rest[[year,stop]]=False
        def to_groups(v):
            lump=t.stack((v[:,stop],v[:,year],1-v[:,stop]-v[:,year]),dim=1)
            restdist=v[:,rest]/lump[:,2:];return lump,restdist
        def kl(ref,alt):return (t.special.xlogy(ref,ref)-t.special.xlogy(ref,alt)).sum(1)
        tt,rr=to_groups(dist['real'][:,h]);res=[]
        for k in ('cat','card','add'):
            aa,bb=to_groups(dist[k][:,h]);within=kl(rr,bb);coarse=kl(tt,aa)
            assert (coarse+tt[:,2]*within-ks[k][:,h]).abs().max()<1e-10
            if k=='card':part=pct(coarse.mean()/km(k))
            res.append(number(within.mean()))
        print('post hoc',mode,'coarse fraction',part,'within rest cat/card/add KL',*res)
        on_line('EXTRA '+mode+' initial cardKL','share '+part);on_line('EXTRA renormalized both '+mode+' except 。年',*res)
        for name in ['parallel58','orthogonal58']:
            val=number(km(name));print('post hoc',mode,name,val);on_line('EXTRA vector '+mode+' '+name,'KL '+val)
    print('decisions A',A,'B',B,'C',C,'broad G,D by mode',broad,'random G positive ON',bool(x['random','次']['G'][:,0].mean()>0))
    assert A and all(B+C+broad) and n>=80
    print('SUPPORTED 3/3; direct replication and reported precision agree')
