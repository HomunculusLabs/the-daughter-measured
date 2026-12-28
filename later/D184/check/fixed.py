"""Rebuild the entire fixed-page table, including E baselines, independently; no D184 code imported."""
import sys
sys.dont_write_bytecode=True
from independent import *
say=logto('fixed.txt');say('FIXED initial',checkpins());m=load(threads=1)
# Read-only observer on this model instance: use pre-softmax vocabulary logits directly, NOT recovered probability residuals.
orig=m._scores
hook={}
def observe(h,name,index):
    scores=orig(h,name,index)
    if name=='pointer':hook['h']=h;hook['scores']=scores
    return scores
m._scores=observe
V=len(m.vocab); signs=m.encode(BR); cal=readj('calibration'); ev=readj('evaluation')
rank,close=order(cal); panel=[M,*rank[:3]]; candidates=set(rank+[M]); seed_ct=Counter(); pool=defaultdict(list)
for s,a,b in jsonlines('eval'):
    for mode,text in [('S',a),('G',b)]:
        for xy,hits in risk(text,candidates if mode=='G' else panel).items():
            seed_ct[mode,xy]+=1
            for idx,(t,positions) in enumerate(hits):pool[mode,xy].append((s,text,t,positions,idx==0))
loc=[x for x in rank if seed_ct['G',x]>=10 and cal[M][0]/2<=cal[x][0]<=cal[M][0]*2]
exp=[x for x in rank if seed_ct['G',x]>=40]
say('independent local line list',loc,'exploratory',exp)
work=[]
for (a,xy),pairs in pool.items():
    for seed,text,t,prior,first in pairs:
        if xy in panel or xy in loc or (first and xy in exp): work.append((a,xy,seed,t,text,prior,first))
        if a=='G' and first and (xy==M or xy in exp):work.append(('E',xy,seed,prior[0]-1,text,(),True))
work.sort(key=lambda w:w[3]); ref={}
for r in tab('pages'):
    key=(r['label'],r['xy'],int(r['seed']),int(r['t']));assert key not in ref;ref[key]=r
assert len(work)==len(ref),(len(work),len(ref))
say('generated page keys',len(work),'source table row count',len(ref))
groups=defaultdict(list);maxerr=0;errp=0;errc=0; nb=0;nv=0; maxarc=0
for chunk in chunks(work,32):
    width=chunk[-1][3]+3; n=len(chunk)
    labels=[]; rows=[]; focus=[]; barred=[]; indices=[]
    for a,xy,seed,t,text,prior,first in chunk:
        pre=text[:t+1]; forced=pre+xy; assert pre[-1] in BR
        rows.append(m.encode(forced.ljust(width,'~')))
        focus.append([*m.encode(xy),0]); indices.append([t,t+1,t+2]);bans=[]
        for j in range(3):
            z=forced[:t+1+j].split('~')[-1]; c=z[-1:] if z else '~'
            ban=set()
            if c not in BR:
                for (l,r),cnt in Counter(pairwise(z)).items():
                    if cnt>1 and l==c and r not in BR:ban.add(m.id[r])
            bans.append(ban)
        assert not bans[0]
        if prior:assert m.id[xy[1]] in bans[1]
        barred.append(bans)
    ids=torch.tensor(rows); tix=torch.tensor(indices); idx=torch.arange(n)[:,None]; want=torch.tensor(focus)
    cache={}; stock=m.forward(ids,cache)[idx,tix].exp()
    features=hook['h'][idx,tix]; logits=features@m.unembed.T + m.W['bias'][tix]
    joint=torch.cat([logits,hook['scores'][idx,tix]],-1).softmax(-1)
    voc=joint[:,:,:V]; ct=joint[:,:,V:]; errc=max(errc,float((ct-cache['copy'][idx,tix]).abs().max()))
    def merge(slots):return voc.scatter_add(2,ids[:,None,:].expand_as(slots),slots)
    errp=max(errp,float((merge(ct)-stock).abs().max()))
    gc=ct.clone(); rc=ct[:,0,:].clone(); data=[]
    for i,(a,xy,seed,t,text,prior,first) in enumerate(chunk):
        key=(a,xy,seed,t); r=ref.pop(key); assert r['boundary']==repr(text[t]) and int(r['first'])==first
        nxt=text[t+1:t+4]; assert len(nxt)==3; x,y=m.encode(xy)
        for j,ban in enumerate(barred[i]):
            for token in ban:gc[i,j,ids[i]==token]=0.
        q=ct[i,0,:t+1].tolist(); pre=text[:t+1]
        budget,over,deduct=arc(pre,q,xy[0],u01(seed)[t]); maxarc=max(maxarc,abs(math.fsum(deduct)-budget))
        rc[i,:t+1]-=torch.tensor(deduct)
        raw=dict(realX=int(nxt[0]==xy[0]),realXY=int(nxt[:2]==xy),realLine=int(nxt[:2]==xy and nxt[2] in BR),
            copyX=budget,overlap=over,openingX=sum(q[j] for j in range(1,t+1) if text[j]==xy[0] and text[j-1] in BR),
            pairX=sum(q[j] for j in prior),vocabX=float(voc[i,0,x]),vocabY=float(voc[i,1,y]),
            ScopyY=float(ct[i,1,ids[i]==y].sum()),GcopyY=float(gc[i,1,ids[i]==y].sum()))
        if prior:
            assert raw['GcopyY']==0.;nb+=1
        data.append((r,raw))
    d=gc.clone(); d[:,0].masked_fill_(ids==want[:,0:1],0); d[:,1].masked_fill_(ids==want[:,1:2],0)
    for sign in signs:d[:,2].masked_fill_(ids==sign,0)
    def sampler(p):
        w=p.clamp_min(0).pow(1/TEMP);w[...,1]=0;return w/w.sum(-1,keepdim=True)
    for name,p in [('S',stock),('V',voc),('G',merge(gc)),('D',merge(d))]:
        prob=sampler(p); val=prob[idx,torch.arange(3)[None,:],want];val[:,2]=prob[:,2,signs].sum(-1)
        for (_,raw),(a,b,c) in zip(data,val.tolist()):
            raw.update({name+s:v for s,v in zip(['a','b','c','ab','abc'],[a,b,c,a*b,a*b*c])})
    sham=sampler(voc[:,0].scatter_add(1,ids,rc))[torch.arange(n),want[:,0]]
    for (r,raw),task,p in zip(data,chunk,sham.tolist()):
        raw['Ra']=p;raw['Rentry']=p*raw['Gb']*raw['Gc']
        for name in 'DVS':
            for k in 'abc':raw[name+'at'+k]=math.prod(raw[(name if j==k else 'G')+j] for j in 'abc')
        assert set(raw)==set(r)-{'xy','t','label','first','boundary','seed'}
        for k,v in raw.items():
            e=abs(float(r[k])-v);assert e<1e-10,(task,k,v,r[k]);maxerr=max(maxerr,e);nv+=1
        raw.update(seed=task[2],first=task[-1],xy=task[1]);groups[task[:2]].append(raw)
assert not ref and errp<1e-10 and errc<1e-10
say('pages.tsv PASS numeric outcomes checked',nv,'max error',maxerr,'stock reconstruction',errp,'copy',errc,'arc mass',maxarc,'GcopyY zero on all',nb,'non-baseline fixed pages')
def mean(rr,k):return math.fsum(r[k] for r in rr)/len(rr)
fkeys=['Gabc','Data','Vata','Vatc','Rentry']; per=defaultdict(lambda:[0.]*len(fkeys))
for mode in 'GS':
    for xy in panel:
        rr=groups[mode,xy]; say('fixed',mode,xy,'seeds',seed_ct[mode,xy],'pages',len(rr),'real X/XY/closed',*(sum(r[k] for r in rr) for k in ('realX','realXY','realLine')))
        def avg(k):return mean(rr,k)
        for name in ('SGV' if xy==M else 'G'):
            p,q,t=[avg(name+z) for z in ['a','ab','abc']];say(name,'chain and full',fmt(p),fmt(q/p),fmt(t/q),fmt(t),'expected',f'{t*len(rr):.4f}')
        for k in (['Data','Vata','Rentry','Vatb','Vatc','Datc'] if xy==M else ['Data']):
            say(k,'complete',fmt(avg(k)),'loss',fmt(1-avg(k)/avg('Gabc')))
        if xy==M:
            v=avg('copyX');say('copy fraction, line starts, two prior lines, sham overlap',fmt(v/(v+avg('vocabX'))),*(fmt(avg(k)/v) for k in ['openingX','pairX','overlap']))
            if mode=='G':
                for r in rr:
                    for j,k in enumerate(fkeys):per[r['seed']][j]+=r[k]
Path('byseed.json').write_text(json.dumps(per))
# Registered bins and local exploratory comparator, check coverage and standardized outcomes.
for stage,which in [('registered',loc),('exploratory',exp)]:
    buckets=[defaultdict(list),defaultdict(list)]
    for xy in [M]+which:
        base={r['seed']:r for r in groups['E',xy]}
        for r in groups['G',xy]:
            kk=(int(r['Vb']/.05),)
            if stage!='registered':
                if not r['first']:continue
                pre=base[r['seed']];kk+=(math.floor(math.log2(pre['Sabc'])),int(pre['Vb']/.05))
            buckets[int(xy!=M)][kk].append(r)
    w,z=buckets; use=w.keys()&z.keys(); msize=sum(len(w[k]) for k in use); nsize=sum(len(z[k]) for k in use)
    ess=msize**2/sum(len(w[k])**2/len(z[k]) for k in use); total=sum(map(len,w.values()))
    say(stage,'coverage',msize,'of',total,'controls',nsize,'ESS',f'{ess:.2f}','bins',len(use),'50% min',msize*2>=total)
    for h in buckets:
        q=[sum(mean(h[k],f)*len(w[k]) for k in use)/msize for f in ['Vb','Gabc','Data']]
        say('Vb Gabc Data and loss',*(f'{v:.6f}' for v in q),f'{1-q[2]/q[1]:.5f}')
# Independently solve linear systems, not areas, to identify the feasible mixtures and recheck every pooled row.
series={}; mu,_,beta=cal[M]
for xy in exp+[M]:
    rr=[r for r in groups['G',xy] if r['first']];assert len(rr)==seed_ct['G',xy]
    series[xy]=torch.tensor([cal[xy][0],cal[xy][2],ev[xy][0],ev[xy][2],mean(rr,'Gabc'),mean(rr,'Data')])
source={tuple(row[k] for k in 'xyz'):row for row in tab('pooled')}; mix=[];em=0.
assert len(source)==sum(1 for _ in tab('pooled'))
for tri in combinations(sorted(exp),3):
    mat=torch.stack([series[x] for x in tri]); A=torch.cat([mat[:,:2],torch.ones(3,1)],1).T
    if abs(torch.linalg.det(A).item())<1e-12:continue
    weights=torch.linalg.solve(A,torch.tensor([mu,beta,1.]));
    if weights.min()<-1e-12:continue
    p=weights@mat; distance=float(weights@(torch.log2(mat[:,0]/mu).square()+((mat[:,1]-beta)/.15).square()))
    loss=float(1-p[5]/p[4]); row=source.pop(tri)
    for k,v in zip('distance2 wx wy wz cal_F cal_B eval_F eval_B G T loss'.split(),[distance,*weights.tolist(),*p.tolist(),loss]):
        e=abs(v-float(row[k]));em=max(em,e);assert e<1e-8,(tri,k,e)
    mix.append((distance,tri,loss))
assert not source
say('pooled.tsv PASS feasible',len(mix),'max absolute error',em,'best',min(mix)[:2],fmt(min(mix)[2]),'moon',fmt(1-series[M][5]/series[M][4]),'range',fmt(min(x[2] for x in mix)),fmt(max(x[2] for x in mix)))
say('ALL FIXED PASS',checkpins())
