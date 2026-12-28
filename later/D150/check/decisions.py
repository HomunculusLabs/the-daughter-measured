"""Recompute every field of the registered block and summary tables from new stock probabilities."""
import torch
torch.set_default_dtype(torch.float64)
from itertools import product
from functools import lru_cache
import math,re,json
from screen_audit import index,output,keys,cues,subjects,vs,owner,read
EPS=1e-9
which=lambda z:torch.log(z[...,0]/z[...,1])
fmt=lambda x:format(x,'+.4f')
frac=lambda n,d:f'{n}/{d}'

def measures(y):
    # Rows: 你 妳 他 她; cols: current, nearby, demonstrative, wh. Work in cue and subject contrasts.
    delta=y[:,1:]-y[:,0,None]
    shift=torch.column_stack([delta,delta[:,-1]-torch.abs(delta[:,:2]).amax(dim=1)])
    pair=y[2:]-y[:2]; person=pair.mean(axis=0)
    values={'I':person[-1]-person[0]}
    for i,k in enumerate(keys):
        values['P'+k]=person[i]
        for j,t in enumerate(['你他','妳她']): values['P'+k+t]=pair[j,i]
        for sl,name in [(slice(0,2),'U'),(slice(2,4),'T')]: values[name+k]=y[sl,i].mean()
    for j,name in enumerate('CNQX'):
        values[name]=shift[:,j].mean()
        for i,s in enumerate(subjects): values[name+s]=shift[i,j]
        values[name+'U'],values[name+'T']=shift[:,j].reshape(2,2).mean(axis=1)
    assert abs(values['I']-values['QT']+values['QU'])<EPS
    return values

def calc(z):
    y=which(z); a=measures(y)
    for j,label in enumerate(['_ne','_ma']):
        raw=measures(torch.log(z[:,:,j]))
        for k in 'Q QU QT PB PW PC PN I'.split(): a[k+label]=raw[k]
    base=y[:,0]; wh=y[:,3]; diff=y[:,1:]-base[:,None]
    a.update(cross=sum((wh>EPS)&(base<-EPS)),opp=sum((wh<-EPS)&(base>EPS)),qpos=sum(wh>base+EPS),
             xpos=sum(diff[:,-1]>torch.abs(diff[:,:2]).amax(dim=1)+EPS),wne=sum(wh>EPS),bma=sum(base<-EPS))
    return a

@lru_cache(None)
def orientations(n):
    return torch.asarray(list(product([-1.,1.],repeat=n)))

def stats(a):
    x=torch.as_tensor(a); n=len(x); pos=int((x>EPS).sum()); neg=int((x< -EPS).sum()); med=torch.quantile(x,.5)
    loo=[torch.cat((x[:i],x[i+1:])).mean().item() for i in range(n)]
    # Flipping subset S subtracts 2*sum(S), so at least as large as observed iff sum(S)<=eps/2.
    subset=(orientations(n)+1)*.5@x
    tail=(subset<=EPS/2).double().mean().item()
    two=(abs(x.sum()-2*subset)>=abs(x.sum())-EPS).double().mean().item()
    return dict(mean=x.mean(),median=med,pos=pos,neg=neg,n=n,loo_min=min(loo),loo_max=max(loo),flip=tail,two=two,
                bar=bool(pos/n>=.75 and med>=.10 and tail<=.025),excess=bool(x.mean()>EPS and 2*pos>n),
                inter=int(torch.sign(med)) if abs(med)>=.10 and two<=.05 and (pos if med>0 else neg)>=.75*n else 0)

def compare(name,a,r):
    assert set(a)==set(r),(name,set(a)^set(r))
    for k,v in a.items():
        if isinstance(v,(str,bool)): assert str(v)==r[k],(name,k,v,r[k])
        else: assert abs(v-float(r[k]))<EPS,(name,k,v,r[k])

def gates(s):
    v={k:all(s[k+i]['bar'] for i in 'UT') for k in 'QCN'}
    v['X']=s['XU']['excess'] and s['XT']['excess']
    v.update(specific=v['X'] and v['Q'],person=s['PB']['bar'] and s['PW']['bar'],I=s['I']['inter'])
    return v

def power(n):
    need=math.ceil(n*.75); signs=orientations(n)
    def prob(r):
        return torch.sum(torch.where(signs>0,r,1-r).prod(axis=1)[(signs>0).sum(axis=1)>=need])
    # Exact sign-only chance and sign-only power as stipulated, no independence across panels inferred.
    text=f'>={need}/{n} P(at 0.5)={prob(.5):.5%} P(at 0.8)={prob(.8):.5%}'
    assert text in output
    print('Sign-only',text)
    for offset,q,nshift,interaction,expect in [(.3,0,0,0,(False,True,0)),(0,.3,0,0,(True,False,0)),(0,.3,.3,0,(False,False,0)),(0,-.3,0,.6,(False,False,1))]:
        # Gate unit fixtures only, no generated observations.
        z=torch.zeros((4,4)); z[2:,:]=offset; z[:,1:3]+=nshift; z[:,3]+=q; z[2:,3]+=interaction
        g=gates({k:stats([v]*n) for k,v in measures(z).items()})
        assert (g['specific'],g['person'],g['I'])==expect

def orientation_stress(a):
    # Exploratory calibration only: retain the empirical absolute block sizes and vary signs.
    # Exact weighted pass probability at iid sign reliabilities; NOT the power of a conjunction.
    patterns=orientations(len(a)); outcomes=patterns*torch.abs(a)
    sums=outcomes.sum(axis=1)
    pval=1-torch.searchsorted(torch.sort(sums).values,sums-EPS,side='left')/len(sums)
    passes=((outcomes>EPS).double().mean(axis=1)>=.75)&(torch.quantile(outcomes,.5,dim=1)>=.1)&(pval<=.025)
    return tuple(torch.where(patterns>0,r,1-r).prod(axis=1)[passes].sum() for r in (.5,.8))

def audit(p,good,exact):
    chosen=good['A']+good['H']
    br=index('blocks.tsv','V frame'); sr=index('summary.tsv','bank frame contrast')
    assert br.keys()==p.keys()
    blocks={key:calc(z) for key,z in p.items()}
    for (v,f),a in blocks.items():
        compare((v,f),dict(bank=owner[v],selected=int(v in chosen),frame=f,V=v,**a),br[v,f])
    fields='QU QT XU XT PB PW PC PN I CU CT NU NT Q X C N'.split()
    assert set(sr)==set(product(good,cues,fields))
    print('Blocks: all values verified including individual pronouns, pair swaps, log components and flips;',len(br),'rows.')
    for b in good: power(len(good[b]))
    print('Thresholds: 75% strictly positive; median >=0.10; exact flip <=0.025 (interaction two-sided <=0.05); X positive mean and strict majority within each person. Unit fixtures passed.')
    def arr(tails,f,k): return torch.stack([blocks[v,f][k] for v in tails])
    def panel(tails,f): return {k:stats(arr(tails,f,k)) for k in fields}
    panels={(b,f):panel(good[b],f) for b,f in product(good,cues)}
    votes={key:gates(s) for key,s in panels.items()}
    for (b,f),s in panels.items():
        for k,values in s.items():
            compare((b,f,k),dict(bank=b,frame=f,contrast=k,**values),sr[b,f,k])
        line='GATES '+b+' '+f+' '+' '.join(f'{k}={int(v)}' for k,v in votes[b,f].items()); assert line in output
        print(line,'medians',' '.join(k+'='+fmt(s[k]['median']) for k in ['QU','QT','PB','PW','I']))
        assert s['PW']['pos']==s['PW']['n'] and s['PW']['flip']<=.025 and (s['PW']['median']>=.10)==(f=='D')
        assert s['PB']['bar'] and s['I']['inter']==0 and s['I']['mean']<0
    print('Complete independent summary match',len(sr),'rows incl. medians, signs, flip fractions, extrema after deleting one, bars and excess.')
    def count(votes,k):
        return sum(bool(g[k]) for g in votes.values()),''.join(f for f in cues if all(votes[b,f][k] for b in good))
    for k in ['Q','C','N','X','specific','person']:
        n,passing=count(votes,k)
        line=f'RESULT {k} panels {n}/{len(votes)} frames {len(passing)}/{len(cues)} which {passing or "-"} '+('SUPPORTED' if len(passing)==len(cues) else 'FRAME-LIMITED' if passing else 'NOT REPLICATED')
        print(line); assert line in output
    # Try to change the frame judgments by deleting a whole predicate in either bank.
    for k in ['specific','person','N','Q','C']:
        flipped=[]
        for v in chosen:
            b=owner[v]; sub=[v1 for v1 in good[b] if v1!=v]
            modified=dict(votes)
            for f in cues: modified[b,f]=gates(panel(sub,f))
            if count(modified,k)[1]!=count(votes,k)[1]: flipped.append((v,count(modified,k)[1]))
        print('Verifier stress test: deleting one predicate changes replicated frames for',k,frac(len(flipped),len(chosen)),flipped)
    print('Verifier-only sensitivity: full marginal bar pass % at observed absolute block sizes with iid sign probabilities 0.5/0.8; not prospective power or conjunction power.')
    for b,f in panels:
        print(b,f,*[k+'='+('/'.join(f'{x:.3%}' for x in orientation_stress(arr(good[b],f,k)))) for k in ['QU','QT','PB','PW','NU','NT']])
    print('Largest leave-one-out mean X across all person/panel groups',max(s[k]['loo_max'] for s in panels.values() for k in ('XU','XT')))
    def aggregate(tails,frames='DFY'):
        zz=torch.concatenate([p[v,f] for v,f in product(tails,frames)])
        y=which(zz); diff=y[:,1:]-y[:,[0]]
        a={k:torch.stack([blocks[v,f][k] for v,f in product(tails,frames)]).mean() for k in fields}
        a.update(n=len(y),npre=len(y)*len(keys),qpos=sum(diff[:,2]>EPS),xpos=sum(diff[:,2]>torch.abs(diff[:,:2]).amax(dim=1)+EPS),
            cross=sum((y[:,3]>EPS)&(y[:,0]<-EPS)),opp=sum((y[:,3]<-EPS)&(y[:,0]>EPS)),nwin=sum(y[:,2]>y[:,3]+EPS),
            both=sum(torch.all(zz[:,3]>zz[:,0],axis=1)),near=sum(diff[:,2]>abs(diff[:,0])+EPS),
            ne=zz[:,:,0].mean(axis=0),ma=zz[:,:,1].mean(axis=0))
        assert torch.max(abs(diff.mean(axis=0)-torch.stack([a['C'],a['N'],a['Q']])))<EPS
        return a
    allres=aggregate(chosen); h=aggregate(good['H']); tag=aggregate(exact); anytail=aggregate(vs)
    desc=lambda r,*names:[fmt(r[k]) for k in names]
    for label,tails in [('A',good['A']),('H',good['H']),('all',chosen)]:
        r=aggregate(tails)
        print('Sample',label,'V',len(tails),'prefixes',r['npre'],'matched',r['n'],'Q N I',*desc(r,'Q','N','I'))
        for f in ['D','F','Y','all']:
            sub='DFY' if f=='all' else f
            a=aggregate(tails,sub); n=a['n']; rate=lambda k:frac(a[k],n)
            row=f'PAIRS {label} {f} 那>哪 in L {rate("nwin")} 哪 beats abs(near shift) {rate("near")} 哪 raises P(呢) {rate("both")} P(嗎) {rate("both")} both {rate("both")}'
            assert a['both']==n and row in output
            assert f'DIRECT {label} {f} mean 哪 minus 那 '+fmt(a['Q']-a['N']) in output
            if f=='all': print(row,'qpos',rate('qpos'),'xpos',rate('xpos'),'cross',rate('cross'),'opp',rate('opp'))
            for k in 'BW':
                j=keys.index(k); pairs=torch.stack([p[v,g][:,j,1] for v,g in product(tails,sub)])
                lowers=frac(torch.count_nonzero(pairs[:,2:]<pairs[:,:2]),len(pairs)*2)
                z=f'PERSON pairs {label} {f} {k} third lowers P(嗎) {lowers}'
                assert z in output
                if f=='D' and label=='all':
                    print(z); allres[k+'_lowers']=lowers
    brieftable=[]
    for f,b in product('DFY','AH'):
        a=aggregate(good[b],f); row=desc(a,'QU','QT','C','N','PB','PW','I'); brieftable.append(row)
        print('FRAME',b,f,*row)
        line=next(l for l in output.splitlines() if l.startswith(f'FRAME SUMMARY {b} {f} '))
        for key,val in zip('QU QT C N PB PW I'.split(),row): assert ' '+key+'='+val in line
    for title,r in [('all-candidates',anytail),('exact-tag',tag)]:
        print('Sensitivity',title,'Q N',*desc(r,'Q','N'))
        line=next(l for l in output.splitlines() if l.startswith('SENSITIVITY '+title+' '))
        for key in ['Q','N']: assert key+'='+fmt(r[key]) in line
    ex=[fmt(which(p['回家','D'])[subjects.index(s),keys.index(k)]) for s,k in [('你','B'),('你','W'),('你','N'),('他','B')]]
    mass=[f'{allres["ma"][k]:.5%}' for k in (0,3)]
    print('Homecoming example',*ex,'all P(嗎) B -> W',*mass)
    # Crosswalk: all numerical tokens, in order, from computed values or the named registered controls/anchors; check receipt line context too.
    def getnum(s): return re.findall(r'D\d+|\d+/\d+|[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?%?',s)
    def valid(text,expect,refs):
        numbers=getnum(text)
        assert numbers==expect,(text,numbers,expect)
        result=[]
        for val,lines in zip(numbers,refs,strict=True):
            matches=[i for i in lines if re.search(r'(?<!\d)'+re.escape(val)+r'(?!\d)',output.splitlines()[i-1])]
            assert matches,(text,val,lines)
            result.append(val+'@'+str(matches[0]))
        return result
    # refs lists are D150/output.txt line numbers. Frontmatter eim1 is a model label, not an observation.
    def ranges(*args): return [[x] if isinstance(x,int) else x for x in args]
    F=lambda n:frac(len(count(votes,n)[1]),len(cues))
    V=lambda n:frac(count(votes,n)[0],len(votes))
    ratio=lambda a,k:frac(a[k],a['n'])
    barcount=lambda k:frac(sum(st[k]['bar'] for st in panels.values()),len(panels))
    expected={2:(['1'],[[1]]),4:(['D150'],[[1]]),10:(ex,ranges(447,447,447,449)),12:(['+0.2654','+0.4161','D99'],[[76]]*3),
        16:([str(allres['npre']),str(len(good['A'])),str(len(good['H']))],ranges(426,51,51)),
        29:([F('specific'),ratio(allres,'qpos'),fmt(allres['Q']),ratio(h,'qpos'),ratio(allres,'xpos'),fmt(allres['N']),V('N'),V('Q'),ratio(allres,'cross'),ratio(h,'cross')],ranges(380,426,427,409,426,427,378,[376,377],426,409)),
        30:([F('person'),barcount('PB'),fmt(allres['I'])],ranges(381,384,427)),
        32:(['75%','0.10','0.025','0.05'],[[68]]*4),
        36:([str(len(chosen)),str(len(vs)),'8/8',str(len(exact)),*desc(tag,'Q','N'),str(len(vs)),*desc(anytail,'Q','N')],ranges(50,50,48,507,507,507,506,506,506)),
        38:(['1.776e-15'],[[511]]),42:([ratio(allres,'both'),*mass,ratio(allres,'nwin')],ranges(563,440,439,563)),
        44:([allres['B_lowers'],allres['W_lowers']],ranges(553,554))}
    for i,j in enumerate([395,412,397,414,399,416]): expected[22+i]=(brieftable[i],[[j]]*7)
    print('Evidence crosswalk: occurrence @ source output.txt line. eim1 label included as 1.')
    total=0
    brief=read('brief.md')
    assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D150') and re.findall(r'^## (.*)$',brief,re.M)==['Verified','What it means','Open questions']
    for i,line in enumerate(brief.splitlines(),1):
        if i in expected or getnum(line):
            mapped=valid(line,*expected[i]); total+=len(mapped); print('brief.md',i,*mapped)
    assert total==len(getnum(brief)); print('brief.md numeric occurrences checked',total)
    idx=read('index_line.txt'); assert len(idx.splitlines())==1 and h['opp']==0
    mapped=valid(idx,['D150',F('specific'),F('person'),ratio(h,'qpos'),*desc(h,'Q','N'),ratio(h,'cross'),*desc(aggregate(good['H'],'D'),'PB','PW')],ranges(1,380,381,409,410,410,409,412,412))
    print('index_line.txt',len(mapped),*mapped)
    follow=read('followups.json'); extra=json.loads(follow)
    assert len(extra)<=2 and all(set(z)=={'title','goal'} and all(isinstance(v,str) and v.strip() for v in z.values()) for z in extra)
    mapped=valid(follow,['D150',ratio(allres,'both'),ratio(allres,'nwin'),'D150'],ranges(1,563,563,1))
    print('followups.json',len(mapped),*mapped,'valid proposals',len(extra))
    print('Checks matched every printed number including the index and the follow-up premises.')
