"""D38-reread. Run via dpy analyze.py from this folder after lock.py seal.
Recompute stock scores by default (or --rescore); --cached uses the pinned scores.
All tests operate on frozen ratings. No inference of scores from the text.
"""
import sys
sys.dont_write_bytecode=True
from unblind import checked, HERE, SRC, WEIGHT, EXPECTED, REGHASH, KEYHASH, sha, Path, json
import csv, re, statistics, itertools
from collections import Counter, defaultdict
from contextlib import redirect_stdout
import torch

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
B=10000
SEAL='f4b8a0349a1532ed922a3dd8b00b01481074bf0a0895208b0d6c539c68732e14'
D38='a4d033dc196baa1b9705e4059c2b132da92a883ac8e8a9eff1acd2d94be8dc4c'

def arr(x): return torch.as_tensor(x,dtype=torch.float64)
def ratio(x,n): return f'{int(x)}/{n} ({int(x)/n:.3f}; {int(x)*100/n:.1f}%)'
def ci(x):
    v=x[torch.isfinite(x)].sort().values
    assert len(v)>=.99*B
    return float(v[int(.025*len(v))]),float(v[int(.975*len(v))-1])
def fmt(t,b):
    l,u=ci(b)
    return f'{float(t):+.3f} [{l:+.3f}, {u:+.3f}]'
def bootstrap(n):
    g=torch.Generator().manual_seed(0)
    v=torch.randint(n,(B,n),generator=g)
    return torch.zeros((B,n)).scatter_add_(1,v,torch.ones(B,n))

def crosscheck(key):
    path=SRC/'output.txt'
    assert sha(path)==D38
    lines=path.read_text().splitlines()
    by={(r['sheet'],r['old']):r for r in key}
    seen=set()
    q=None
    for l in lines:
        if m:=re.match(r'SHEET (\d) UNBLINDED',l):
            q=int(m[1]);continue
        m=re.fullmatch(r'#(\d+) (\d+) at ([^:]+): (\d) (.) guess ([.\d]+)  (.*)',l)
        if not m: continue
        n,s,arms,mk,fault,guess,t=m.groups(); idx=q,int(n)
        assert idx not in seen
        r=by[idx]
        assert (int(s),int(mk),fault,float(guess)*4,t)==(r['seed'],r['opus'],r['orig_fault'],r['guess'],r['text'])
        if r['plant']:
            _,arm,_,score=arms.split()
            assert r['at']==[4 if arm=='ON' else 0]
            r['D24']=int(score)
        else:
            assert [float(a)*4 for a in arms.split('+')]==r['at']
        seen.add(idx)
    assert seen==set(by)
    print('PASS D38 output.txt sha256',D38)
    print('original item table: match all source number / seed / arm / mark / fault / guess / text',ratio(len(seen),len(key)))
    print('original generator gates (already D38, not re-generated):')
    for l in lines:
        if ('identical' in l and 'generate' in l) or 'weights sha256:' in l or "prompt '~'" in l: print('  D38:',l)

def confidence(key):
    path=Path('confidence.json')
    if not path.exists() or '--cached' not in sys.argv:
        from score import model_scores
        model_scores(key)
    assert sha(path)=='cdf1f3a6ece2d56a246de07e61055398435450b6dd5f61c83a7bcb5a39f7feaf'
    doc=json.loads(path.read_text())
    assert (doc['prereg'],doc['seal'],doc['key'],doc['weights_start'],doc['weights_end'],doc['cpu_threads'],doc['score_py'])==(REGHASH,SEAL,KEYHASH,EXPECTED,EXPECTED,1,sha('score.py'))
    assert set(doc['scores'])=={r['id'] for r in key if r['sheet']>1}
    assert doc['ritual']+'\n'==Path('poem.txt').read_text()
    print('confidence.json',sha(path),'stock threads=1 logprob geometric mean after ~, incl. punctuation and line breaks')
    print('model run before/after weights:',doc['weights_start'],doc['weights_end'])
    for r in key:
        r['conf']=doc['scores'].get(r['id'],'')
        t=r['text'];r['cue']=1-len(set(zip(t,t[1:])))/(len(t)-1)
        r['setting']='+'.join(f'{a/4:g}' for a in r['at'])
    print('ritual seed 20261225 poem.txt',sha('poem.txt'))

def kappa(cm):
    # cm[...,old,new], linear loss |i-j|; factor 1/2 cancels.
    d=(torch.arange(3)[:,None]-torch.arange(3)).abs().double()
    p=cm/cm.sum((-1,-2),keepdim=True)
    exp=p.sum(-1,keepdim=True)*p.sum(-2,keepdim=True)
    return 1-(p*d).sum((-1,-2))/(exp*d).sum((-1,-2))

def agree(rows,label):
    seeds=sorted({r['seed'] for r in rows});n=len(rows)
    ix={s:i for i,s in enumerate(seeds)}
    x=torch.zeros((len(seeds),9))
    for r in rows: x[ix[r['seed']],3*r['opus']+r['astra']]+=1
    bs=bootstrap(len(seeds));cm=x.sum(0).reshape(3,3);sim=(bs@x).reshape(B,3,3)
    kap=kappa(cm);K=kappa(sim)
    exact=cm.trace();severe=cm[0,2]+cm[2,0];binary=cm[:2,:2].sum()+cm[2,2]
    margin=cm.sum(1);nm=cm.sum(0)
    correct=kappa(torch.diag(margin))
    assert abs(float(correct)-1)<1e-10
    g=torch.Generator().manual_seed(3838)
    a=arr([r['opus'] for r in rows]);b=arr([r['astra'] for r in rows])
    denom=float((a[:,None]-b[None,:]).abs().mean());null=[]
    for _ in range(B//250):
        sh=torch.rand((250,n),generator=g).argsort(dim=1)
        null.append(1-(a[sh]-b).abs().mean(1)/denom)
    null=torch.cat(null)
    assert abs(float(kap)-(1-float((a-b).abs().mean())/denom))<1e-10
    print('\nA',label,'shown row n',n,'seeds',len(seeds),'3x3 rows=Opus 0,1,2 cols=Astra 0,1,2:',cm.int().tolist())
    print('exact',ratio(exact,n),'severe 0<->2',ratio(severe,n),'good/not agreement',ratio(binary,n),'linear kappa',fmt(kap,K))
    print('good overlap',int(cm[2,2]),'Opus only',int(cm[2,:2].sum()),'Astra only',int(cm[:2,2].sum()),'both reject',int(cm[:2,:2].sum()))
    print('Opus good',ratio(margin[2],n),'Astra good',ratio(nm[2],n),'means %.3f vs %.3f'%(a.mean(),b.mean()),'new lower',ratio((b<a).sum(),n),'higher',ratio((b>a).sum(),n))
    d=torch.arange(3)[None,:]-torch.arange(3)[:,None]
    bias=(sim*d).sum((1,2))/sim.sum((1,2)); ds=(sim[:, :,2].sum(1)-sim[:,2,:].sum(1))/sim.sum((1,2))
    print('Astra minus Opus mean',fmt((b-a).mean(),bias),'good share',fmt((nm[2]-margin[2])/n,ds))
    print('control: identity %.3f; shuffled κ mean and central 95%%'%correct,fmt(null.mean(),null),'shuffles >=0.40',ratio((null>=.4).sum(),B))
    co=[r for r in rows if r['opus']!=2 and r['astra']!=2]
    print('fault agrees among shared non-2',ratio(sum(r['fault']==r['orig_fault'] for r in co),len(co)),dict(Counter(r['orig_fault']+'->'+r['fault'] for r in co)))
    if label=='plants':
        print('D24 reference mean %.3f'%statistics.mean(r['D24'] for r in rows))
        for name in ('opus','astra'):
            print('exact versus D24',name,ratio(sum(r[name]==r['D24'] for r in rows),n))
        assert sum(r['opus']==r['D24'] for r in rows)==23
    # Post-unblind: a hard ceiling for agreement at these score frequencies.
    # Matching sorted marginals minimises total absolute discrepancy by uncrossing.
    bound=1-float((a.sort().values-b.sort().values).abs().mean())/denom
    assert bound>=float(kap)-1e-12
    print('exploratory fixed-margin maximum linear kappa %.3f; observed %.3f'%(bound,kap))
    return float(kap)>=.4 and ci(K)[0]>0

def signflip(x):
    f=torch.randint(2,(B,len(x)),generator=torch.Generator().manual_seed(0)).double()*2-1
    return (1+int(((f@x).abs()>=x.sum().abs()-1e-10).sum()))/(1+B)

def holm(ps):
    hi=0;adj=[0]*len(ps)
    for j,i in enumerate(sorted(range(len(ps)),key=ps.__getitem__)):
        hi=max(hi,min(1.,(len(ps)-j)*ps[i]));adj[i]=hi
    return adj

def sweet(M,y,Y):
    mid=y[1:4].mean();Mid=Y[:,1:4].mean(1)
    vs=[Mid-Y[:,k] for k in [0,4]]
    ok=all(ci(d)[0]>0 for d in vs)
    print('middle mean vs 0',fmt(mid-y[0],vs[0]),'vs 1',fmt(mid-y[4],vs[1]),'rule i',ok)
    both=[[signflip(M[:,k]-M[:,e]) for e in (0,4)] for k in (1,2,3)]
    for k,(p,h) in enumerate(zip(both,holm([max(l) for l in both])),1):
        hit=bool(y[k]>max(y[0],y[4]) and h<.05)
        print(f'{k/4:g} vs 0',fmt(y[k]-y[0],Y[:,k]-Y[:,0]),'vs 1',fmt(y[k]-y[4],Y[:,k]-Y[:,4]),'p %.4f %.4f Holm %.4f rule ii'%(*p,h),hit)
        ok=ok or hit
    return ok

def dial(q,grid,bs):
    n=len(grid);K=len(grid[0]);x=torch.arange(K)/4
    w=(x-x.mean())/(x-x.mean()).square().sum()
    slopes=[];ups=[];humps=[];marks=[]
    for name,why in [('opus','orig_fault'),('astra','fault')]:
        M=arr([[r[name] for r in row] for row in grid]);marks.append(M)
        G=(M==2).double();y=M.mean(0);Y=bs@M/n;g=G.mean(0);U=bs@G/n
        print('\nB sheet',q,name,'n',n,'per setting; dial: good, almost, broken, mean, faults')
        count=G.sum(0).int().tolist()
        if name=='opus':
            assert count=={1:[51,45,45,45,46],2:[58,54,39,41,38],3:[64,65,53]}[q]
        print('good counts',' / '.join(map(str,count)),'of',n,'; means',' / '.join(f'{t:.3f}' for t in y))
        for i in range(K):
            faults=Counter(row[i][why] for row in grid)
            print(f'  {i/4:g}',ratio(count[i],n),int((M[:,i]==1).sum()),int((M[:,i]==0).sum()),fmt(y[i],Y[:,i]),'s/r/h',*(faults[t] for t in 'srh'))
        t,T=y@w,Y@w; slopes.append((t,T)); ups.append((g@w,U@w))
        print('OLS mean-mark change per unit',fmt(t,T),'good-share slope',fmt(g@w,U@w),'rough 80%% detectable slope %.3f'%(2.80*T.std()))
        print('last minus first mean',fmt(y[-1]-y[0],Y[:,-1]-Y[:,0]),'good share',fmt(g[-1]-g[0],U[:,-1]-U[:,0]))
        print('adjacent (lower dial minus higher) mean:', '; '.join(f'{i/4:g} vs {(i+1)/4:g} '+fmt(y[i]-y[i+1],Y[:,i]-Y[:,i+1]) for i in range(K-1)))
        if K==5:
            humps.append(sweet(M,y,Y))
            print('sweet spot',humps[-1])
        else: print('sheet 3 slope is scaled to a full unit, outside observed half-dial; descriptive step 0.25 minus 0.5',fmt(y[1]-y[2],Y[:,1]-Y[:,2]))
        if name=='opus' and q in (1,2):
            assert abs(t-[-1,-.070,-.296][q])<1e-10
            assert not humps[-1]
    for kind,pair in [('marks',slopes),('good',ups)]:
        (t,T),(s,S)=pair
        print('slope Astra minus Opus',kind,fmt(s-t,S-T))
    if K==5:
        lo,hi=ci(slopes[1][1]);return hi<0,lo<=0<=hi,humps[1]

def rank(x):
    x=x.flatten(); v,idx=x.sort(); _,counts=torch.unique_consecutive(v,return_counts=True)
    ranks=counts.cumsum(0)-(counts-1)/2
    out=torch.empty_like(x);out[idx]=torch.repeat_interleave(ranks,counts);return out

def rho(a,b): return float(torch.corrcoef(torch.stack([rank(a),rank(b)]))[0,1])

def select(q,grid,bs):
    C=arr([[r['conf'] for r in row] for row in grid]);n,K=C.shape
    tier=torch.zeros_like(C,dtype=torch.bool)
    for i in range(K):
        order=C[:,i].argsort(descending=True)
        assert C[order[n//3-1],i]>C[order[n//3],i]
        tier[order[:n//3],i]=True
        for j in range(n):
            if tier[j,i]: grid[j][i].setdefault('selected',[]).append(f'{i/4:g}')
    print('\nC sheet',q,'stock confidence within setting; pooled over arms, floor(n/3) per arm; conditional on frozen cutoff')
    print('cutoff ties: none')
    diffs=[]
    for name in ['opus','astra','both']:
        A=arr([[r['astra'] for r in row] for row in grid]);O=arr([[r['opus'] for r in row] for row in grid]);M=O if name=='opus' else A
        good=(M==2) if name!='both' else ((A==2)&(O==2))
        a,b=[int((good&z).sum()) for z in (tier,~tier)];nt,nr=int(tier.sum()),int((~tier).sum())
        if name=='opus': assert (a,b)=={2:(123,107),3:(84,98)}[q]
        t,r=[(bs@(good&z).double().sum(1))/(bs@z.double().sum(1)) for z in (tier,~tier)]
        delta=a/nt-b/nr;D=t-r;diffs.append((delta,D))
        print(name,'good | surest',ratio(a,nt),'vs rest',ratio(b,nr),'gain',fmt(delta,D),'%.1f pp'%(100*delta))
        print('by dial top/rest:','; '.join(f'{i/4:g}: {int((good[:,i]&tier[:,i]).sum())}/{n//3} vs {int((good[:,i]&~tier[:,i]).sum())}/{n-n//3}' for i in range(K)))
        if name!='both':
            L=arr([[len(z['text']) for z in row] for row in grid]);partial=[];plain=[]
            for i in range(K):
                u,v,w=[z[:,i] for z in (M,C,L)];ab,ac,bc=rho(u,v),rho(u,w),rho(v,w)
                partial.append((ab-ac*bc)/((1-ac*ac)*(1-bc*bc))**.5);plain.append(ab)
            print('descriptive mean within-arm Spearman vs confidence %+.3f; length partial %+.3f'%(statistics.mean(plain),statistics.mean(partial)))
    (d0,D0),(d1,D1),_=diffs
    print('Astra minus Opus selection gain',fmt(d1-d0,D1-D0))
    # Sensitivity: do both readers still benefit when 愛你 is entirely absent?
    keep=arr([['愛你' not in z['text'] for z in row] for row in grid]).bool()
    for label,mask in [('without 愛你',keep),('with 愛你',~keep)]:
        print('exploratory',label,'(unchanged rank cut; unadjusted)')
        for title,flag in [('top',tier),('rest',~tier)]:
            z=flag&mask
            print(' ',title,'Opus',ratio(((O==2)&z).sum(),int(z.sum())),'Astra',ratio(((A==2)&z).sum(),int(z.sum())),'both',ratio(((A==2)&(O==2)&z).sum(),int(z.sum())))
    return d1>=.10 and ci(D1)[0]>0

def accounting(q,grid,bs):
    # Post-unblind. 2 - observed mark = 0 on good texts; otherwise assign
    # the full shortfall to the one fault named on the blind sheet.
    if q==3: return
    print('\nExploratory sheet',q,'accounting only: signed contributions of named faults to total slope (not adjusted or causal)')
    w=arr([-.8,-.4,0.,.4,.8]);n=len(grid)
    for name,reason in [('opus','orig_fault'),('astra','fault')]:
        M=arr([[r[name] for r in row] for row in grid]);add=torch.zeros_like(M)
        for f in ['r','s','h']:
            present=arr([[r[reason]==f for r in row] for row in grid])
            penalty=(M-2)*present;add+=penalty
            slope=penalty@w
            print(name,f,'flags by arm',present.sum(0).int().tolist(),'points lost',(-penalty.sum(0)).int().tolist(),'slope',fmt(slope.mean(),bs@slope/n))
        assert (add==M-2).all()
        # Independent of the chosen reason: one ordinal gap decomposes into
        # effects on two cumulative thresholds (not broken; good).
        for title,v in [('not broken (>0)',M>0),('good (=2)',M==2)]:
            d=v.double()@w
            print(name,title,'slope',fmt(d.mean(),bs@d/n))

def leakage(q,grid,bs):
    n,K=len(grid),len(grid[0]);true=arr([list(range(K))]*n)
    print('\nD diagnostic sheet',q,'style leakage. No Astra dial guesses.')
    for name in ['guess','cue']:
        v=arr([[z[name] for z in row] for row in grid]); end=v[:,-1]-v[:,0]; win=(end.sign()+1)/2
        print('Opus guesses' if name=='guess' else '1-distinct-bigram fraction', 'rank vs actual %+.3f'%rho(true,v),'last > first half ties %.1f/%d'%(win.sum(),n),fmt(win.mean(),bs@win/n),'ties',int((end==0).sum()))
        if name=='guess':print('Opus exact dial',ratio((v==true).sum(),n*K),'nominal chance %.3f'%(1/K))
    for name in ['opus','astra']:
        m=arr([[z[name] for z in row] for row in grid]); s=arr([[z['cue'] for z in row] for row in grid])
        print(name,'within-dial mean Spearman mark vs cue %+.3f'%statistics.mean(rho(s[:,i],m[:,i]) for i in range(K)))

def order_checks(key):
    print('\nD order diagnostics: displayed rows, not expanded. First and last halves of each shuffled format; includes plants separately below.')
    by=defaultdict(list)
    for r in key:by[r['text']].append(r)
    dup=[(x,y) for group in by.values() for x,y in itertools.combinations(group,2)]
    print('exact duplicate pairs across displayed rows:',len(dup),'out of',len(key),'rows; distinct verbatim strings',len(by))
    for x,y in dup:print('repeated',x['id'],y['id'],x['text'],'Astra',x['astra'],y['astra'],'Opus',x['opus'],y['opus'])
    for q in (1,2,3,0):
        rows=[r for r in key if (0 if r['plant'] else r['sheet'])==q]
        limit=(418 if q in (1,0) else 721)//2
        print('sheet',q if q else 'plants','by blind order')
        for f in [True,False]:
            g=[r for r in rows if (r['pos']<=limit)==f]
            print('  first' if f else '  last',len(g),'Opus %.3f Astra %.3f bias %+.3f mean dial %.3f'%tuple(statistics.mean(a) for a in ([r['opus'] for r in g],[r['astra'] for r in g],[r['astra']-r['opus'] for r in g],[statistics.mean(r['at'])/4 for r in g])))

def export(key):
    fields=['id','sheet','old','seed','setting','plant','D24','opus','orig_fault','astra','fault','guess','conf','selected','cue','text']
    with open('paired.tsv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,delimiter='\t',extrasaction='ignore');w.writeheader()
        for r in key:w.writerow(dict(r,selected='+'.join(r.get('selected',[])),guess=r['guess']/4))
    print('paired.tsv sha256',sha('paired.tsv'),'one row per judgment; setting(s) separated by +; selected = confidence-top arms, guess = original reader')
    print('Illustrations: original D38 example seed; first cases by blind id of each disagreement type per sheet; conspicuous loop')
    seen=set()
    for r in key:
        k=r['sheet'],r['opus'],r['astra']
        if r['seed']==391003 or (r['opus']!=r['astra'] and k not in seen and not r['plant']) or r['id'] in ('P294','S646','S352','S167'):
            print(r['id'],'sheet',r['sheet'],'seed',r['seed'],'setting',r['setting'],'Opus',r['opus'],r['orig_fault'],'Astra',r['astra'],r['fault'],r['text'])
            seen.add(k)

def main():
    print('20261225-burn-D38-reread | daughter-eim1 EIM-1 | source 20261224-wave4-D38 | D24 rubric | Opus vs Astra | 2026-12-25')
    print('D38 | reader-only replication | 0 broken, 1 almost, 2 reads well | s wording, h fit, r stuck')
    print('Design: label blind, hypothesis aware. Same matched seeds. Shuffled strata P poems / S both stanza sets. 10–30 chars last eligible closed stanza at every arm.')
    print('10,000 paired seed bootstrap draws, percentile 95% intervals; 10,000 paired sign flips plus one, 2-sided, Holm over 3 maxima per primary sheet; generator seed 0')
    print('A kappa >= 0.40 and lower > 0; B stanza slope negative, poem unresolved, neither sweet (Holm < 0.05 or pooled middle rule); C extension gain >= 0.10 lower > 0')
    print('pre-lock transcription fixes only S179 S619 S711; 3 copied text checks, 0 marks changed; see audit.md')
    assert sha('marks-locked.sha256')==SEAL
    rows=checked();crosscheck(rows);confidence(rows)
    agree([r for r in rows if r['plant']],'plants')
    A={};Bchecks={};C={}
    for q in [1,2,3]:
        pool=[r for r in rows if r['sheet']==q and not r['plant']]
        A[q]=agree(pool,'sheet '+str(q))
        d={(r['seed'],a):r for r in pool for a in r['at']};seeds=sorted(set(s for s,_ in d))
        grid=[[d[s,i] for i in range(3 if q==3 else 5)] for s in seeds]
        b=bootstrap(len(grid))
        Bchecks[q]=dial(q,grid,b)
        if q>1:C[q]=select(q,grid,b)
        leakage(q,grid,b)
        accounting(q,grid,b)
    order_checks(rows)
    no_sweet=not(Bchecks[1][2] or Bchecks[2][2])
    tests=dict(A_poem=A[1],A_stanza=A[2],B_stanza_negative=Bchecks[2][0],B_poem_unresolved=Bchecks[1][1],B_neither_sweet=no_sweet,C_extension=C[3])
    print('\nD38 P3 with Astra scores (negative poem slope AND no sweet spot):',Bchecks[1][0] and no_sweet)
    print('RULES',tests)
    verdict='REPLICATED' if all(tests.values()) else 'PARTIALLY' if any(tests.values()) else 'FAILED'
    print('VERDICT',verdict,f'{sum(tests.values())}/{len(tests)}','reader checks only, not original non-reader tests')
    export(rows)
    print('sha256 analyze.py',sha('analyze.py'))
    assert sha(WEIGHT)==EXPECTED and sha('marks-locked.sha256')==SEAL and sha('PREREG.md')==REGHASH
    print('PASS source, exact original counts/slopes, control identities, lock, preregistration and weights unchanged',sha(WEIGHT))
    print('deviations: none')

if __name__=='__main__':
    with open('output.txt','w',encoding='utf8') as out, redirect_stdout(out):main()
    print('Completed',sha('output.txt'),file=sys.stderr)
