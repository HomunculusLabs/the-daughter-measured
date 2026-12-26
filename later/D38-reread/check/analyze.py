"""Recompute D38-reread statistics on evidence.py's text-joined records.
This verifier uses none of the rereader's code. For the published Monte Carlo
estimates it uses matching random draws; separate controls use other streams and
exact finite sign enumeration. Output line IDs refer to the hash-pinned source.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from contextlib import redirect_stdout
import csv, json, re, math, statistics as st
from collections import Counter, defaultdict
from fractions import Fraction
import torch
from evidence import R, D, HOME, W, expected, sha, text, lines, doc, dial

torch.set_num_threads(1)
T=torch.float64
B=10000
src=['']+lines(R/'output.txt')
checks=Counter()
differences=[]

def hit(line,*parts):
    for part in parts:
        if str(part) not in src[line]:
            differences.append((line,part,src[line]))
            print('CHECK mismatch:',differences[-1])
        checks[line]+=1

def rng(seed=0):return torch.Generator().manual_seed(seed)

def ci(v):
    assert len(v)==B and torch.isfinite(v).all()
    # D38 drops 250 draws in each tail.
    return float(v.kthvalue(251).values),float(v.kthvalue(9750).values)

def val(v,b):return f'{float(v):+.3f} [{ci(b)[0]:+.3f}, {ci(b)[1]:+.3f}]'

def frac(k,n):return f'{int(k)}/{n}'

def scan():
    assert sha(R/'output.txt')=='51e72730e0d5b35da0bfc87ba4344365e9f2902ee0b02bc931d75a458795cbc0'
    assert sha(R/'brief.md')=='d0bddfae1efaf7f3a641c29457126bb54a0dc16fc662b071ef8ce9e7ec29f15e'
    assert sha(HOME/'PREREG.md')=='fb6675381b0fd63dcc9f825a46caf375e35285adc5b15d472516bcddb51913ca'
    # Local source anchors for each number-bearing line in the proposed filing.
    refs={2:[1],4:[1],8:[1,273],10:[1,10,26,27,30,32],12:[2,4,30],14:[],
          16:[59,61],17:[121,123],18:[201,203],19:[1,47,49],
          21:[4,5,58,60,63,64,65,125,203,207],23:[85,86,87,88,89],25:[68],26:[84],27:[130],28:[146],29:[210],30:[220],32:[2],
          34:[136,152,160],35:[74,90,98,271],36:[90,152],38:[1,93,155,156,217,227],
          40:[5,168,233,236,239,241,243,244],46:[72,88,109,114,136,152,190,195],48:[279,289],50:[3,34,104,184],56:[1]}
    pattern=r'[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:/\d+)?%?'
    assert text(R/'brief.md').startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ')
    assert re.findall('^## .*',text(R/'brief.md'),re.M)==['## Verified','## What it means','## Open questions']
    assert len(lines(R/'index_line.txt'))==1
    for file in ('brief.md','index_line.txt'):
        count=0
        for i,line in enumerate(lines(R/file),1):
            tokens=re.findall(pattern,line)
            if not tokens:continue
            j=refs[i] if file=='brief.md' else [1,10,59,90,121,152,239,273]
            missing=[t for t in tokens if not any(t in src[l] for l in j)]
            assert not missing,(i,line,missing,j)
            print(file,'L'+str(i),'-> source output lines',','.join(map(str,j)),':',' '.join(tokens));count+=len(tokens)
        print('Literal number checks in relevant sections',file,count,'missing 0')
    assert len(doc(R/'followups.json'))<=2
    for x in doc(R/'followups.json'):assert set(x)=={'title','goal'}
    print('PASS file structure. Next: independent contextual recomputation. No source numbers used as estimates.')

def agreement(rows,q,seeds,idx):
    # Linear weighted kappa = 1 - threshold mismatches / expected threshold mismatches,
    # summed over the two splits 0|12 and 01|2. Max kappa: minimum marginal crossings.
    n=len(rows);u=[r['o'] for r in rows];v=[r['a'] for r in rows]
    pop=defaultdict(list)
    for r in rows:pop[r['s']].append((r['o'],r['a']))
    summary=[]
    for s in seeds:
        z=pop[s];summary.append([len(z),sum(abs(i-j) for i,j in z)]+[sum(pair[h]>cut for pair in z) for cut in (0,1) for h in (0,1)])
    t=torch.tensor(summary,dtype=T)
    a=torch.cat((t.sum(0,keepdim=True),t[idx].sum(1)),0)
    size,miss,x,y,z,w=a.T
    denom=x+y-2*x*y/size+z+w-2*z*w/size
    kap=1-miss/denom; cap=1-((x-y).abs()+(z-w).abs())/denom
    assert (kap<=cap+1e-14).all()
    conf=[[sum(i==a and j==b for i,j in zip(u,v)) for b in range(3)] for a in range(3)]
    shared=[r for r in rows if r['o']<2 and r['a']<2]
    same=sum(i==j for i,j in zip(u,v));contra=sum(abs(i-j)==2 for i,j in zip(u,v));why=sum(r['fo']==r['fa'] for r in shared)
    higher=sum(i<j for i,j in zip(u,v));lower=sum(i>j for i,j in zip(u,v))
    k=val(kap[0],kap[1:]); mx=f'{float(cap[0]):.3f}'
    print('A sheet',q,'shown',n,'seeds',len(seeds),'Opus rows Astra cols',conf)
    print('exact',frac(same,n),'kappa',k,'max',mx,'good Opus',frac(u.count(2),n),'Astra',frac(v.count(2),n),'0<->2',contra,'Astra higher',frac(higher,n),'fault agreement',frac(why,len(shared)))
    line=[46,58,120,200][q];hit(line,str(conf),f'shown row n {n} seeds {len(seeds)}')
    hit(line+1,'exact '+frac(same,n),'severe 0<->2 '+frac(contra,n),'good/not agreement '+frac(len(shared)+conf[2][2],n),'linear kappa '+k)
    hit(line+2,f'good overlap {conf[2][2]} Opus only {sum(conf[2][:2])} Astra only {conf[0][2]+conf[1][2]} both reject {len(shared)}')
    hit(line+3,'Opus good '+frac(u.count(2),n),'Astra good '+frac(v.count(2),n),'higher '+frac(higher,n),'lower '+frac(lower,n))
    hit(line+6,'fault agrees among shared non-2 '+frac(why,len(shared)))
    hit(line+(7 if q else 10),'maximum linear kappa '+mx)
    # Explicit identity, shuffle with matching random stream and row ordering.
    old=torch.tensor(u,dtype=T);new=torch.tensor(v,dtype=T)
    ident=1-float((old-old).abs().sum())/float((old[:,None]-old).abs().sum()/n)
    assert ident==1 and float((old[:,None]-new).abs().sum()/n)==float(denom[0]) or (ident==1 and abs(float((old[:,None]-new).abs().sum()/n-denom[0]))<1e-10)
    g=rng(3838); draws=[]
    for _ in range(100):
        rank=torch.rand(100,n,generator=g,dtype=T).sort(1).indices
        draws.append(1-(old[rank]-new).abs().sum(1)/denom[0])
    null=torch.cat(draws);ge=int((null>=.4).sum());hit(line+5,'identity 1.000','shuffles >=0.40 '+frac(ge,B),val(null.mean(),null))
    print('identity',ident,'shuffles >=0.40',frac(ge,B),'null',val(null.mean(),null))
    if not q:
        hit(53,f"{st.mean(int(r['d24']) for r in rows):.3f}")
        for h,who in enumerate(['o','a']): hit(54+h,frac(sum(int(r['d24'])==r[who] for r in rows),n))
    return bool(kap[0]>=.4 and ci(kap[1:])[0]>0)

def exact_two_sided(d):
    # Count all assignments for discordant pairs by accumulating the polynomial.
    pm={0:1}
    for y in map(abs,d):
        if y:
            add=Counter()
            for u,n in pm.items():add[u-y]+=n;add[u+y]+=n
            pm=add
    return sum(v for k,v in pm.items() if abs(k)>=abs(sum(d)))/sum(pm.values())

def adjusted(p):
    # step-down adjusted p for each hypothesis; ties take first position.
    return [min(1,max(r*sum(s>=r for s in p) for r in p if r<=v)) for v in p]

def sweet(M,idx,line=None):
    mid=M[:,1:-1].mean(1); C=torch.stack([mid-M[:,e] for e in [0,4]],1)
    # Print in D38's order of arithmetic at decimal half-ties, but test
    # the pooled individual paired differences directly.
    y=M.mean(0);draw=M[idx].mean(1)
    pool=[val(y[1:4].mean()-y[e],draw[:,1:4].mean(1)-draw[:,e]) for e in (0,4)]
    rule=all(ci(c[idx].mean(1))[0]>0 for c in C.T)
    if line:hit(line,'middle mean vs 0 '+pool[0]+' vs 1 '+pool[1],str(rule));print('middle minus 0 and 1',*pool)
    # D38 Monte Carlo sign test, plus exact sensitivity.
    neg=torch.randint(0,2,(B,len(M)),generator=rng())==0
    p=[];exact=[];est=[];better=[]
    for i in (1,2,3):
        diffs=[M[:,i]-M[:,e] for e in (0,4)];ps=[];es=[]
        better.append(all(d.sum()>0 for d in diffs))
        for d in diffs:
            totals=torch.where(neg,-d,d).sum(1)
            ps.append((1+int((totals.abs()>=abs(d.sum())).sum()))/(B+1))
            es.append(exact_two_sided(d.int().tolist()))
        # Print the difference of the two means (D38 ordering matters at decimal half-ties).
        p.append(ps);exact.append(max(es));est.append([val(M[:,i].mean()-M[:,e].mean(),M[:,i][idx].mean(1)-M[:,e][idx].mean(1)) for e in (0,4)])
    h=adjusted(list(map(max,p)));he=adjusted(exact)
    if line:
        for i in range(3):
            entry=f'{(i+1)/4:g} vs 0 {est[i][0]} vs 1 {est[i][1]} p {p[i][0]:.4f} {p[i][1]:.4f} Holm {h[i]:.4f}'
            hit(line+i+1,entry);print(entry,f'(exact Holm {he[i]:.4f})')
    yes=rule or any(b and pv<.05 for b,pv in zip(better,h))
    assert yes==(rule or any(b and pv<.05 for b,pv in zip(better,he)))
    if line:hit(line+4,'sweet spot '+str(yes))
    return yes

def curve(q,grid,idx):
    n=len(grid);K=len(grid[0]);alphas=[j/4 for j in range(K)]
    # Fit by integer cross-products on each seed, then resample fitted changes.
    coeff=torch.arange(0,K,dtype=T)-((K-1)/2)
    def slope(m):return ((m*coeff).sum(1)*4)/float(coeff.square().sum())
    vals={};dest={};sweet_events=[]
    tall={}
    for who in ('o','a'):
        name='opus' if who=='o' else 'astra'
        M=torch.tensor([[r[who] for r in row] for row in grid],dtype=T);tall[who]=M
        good=(M==2).double();c=good.sum(0).int().tolist()
        l={(1,'o'):67,(1,'a'):83,(2,'o'):129,(2,'a'):145,(3,'o'):209,(3,'a'):219}[q,who]
        hit(l,f'sheet {q} {name} n {n} per setting');hit(l+1,'good counts '+' / '.join(map(str,c))+f' of {n} ')
        print('B sheet',q,name,'dial',alphas,'good',c,'of',n)
        for j in range(K):
            fault=Counter(row[j]['f'+who] for row in grid)
            hit(l+2+j,f'{alphas[j]:g} {c[j]}/{n}',f"s/r/h {fault['s']} {fault['r']} {fault['h']}")
        S=slope(M);G=slope(good);vals[who]=S;dest[who]=G
        b=S[idx].mean(1);bg=G[idx].mean(1)
        estimate=val(S.mean(),b);share=val(G.mean(),bg);mde=f'{2.8*float(b.std()):.3f}'
        hit(l+K+2,'OLS mean-mark change per unit '+estimate,'good-share slope '+share,'rough 80% detectable slope '+mde)
        print('slope',estimate,'good-share slope',share,'80% rough detectable',mde)
        if q<3:
            sweet_events.append(sweet(M,idx,l+10));penalty=[]
            base={(1,'o'):109,(1,'a'):114,(2,'o'):189,(2,'a'):194}[q,who]
            for h,f in enumerate('rsh'):
                mask=torch.tensor([[r['f'+who]==f for r in row] for row in grid]);loss=(2-M)*mask
                term=-slope(loss);penalty.append(term)
                flags=mask.sum(0).tolist();pts=loss.sum(0).int().tolist()
                stmt=f'{name} {f} flags by arm {flags} points lost {pts} slope '+val(term.mean(),term[idx].mean(1))
                print(stmt);hit(base+h,stmt)
            assert torch.allclose(sum(penalty),S)
        else:
            d=M[:,1]-M[:,2]; step=val(d.mean(),d[idx].mean(1));hit(l+8,'0.25 minus 0.5 '+step);print('extension step',step)
    for suf,allvals in enumerate([vals,dest]):
        d=allvals['a']-allvals['o'];r=val(d.mean(),d[idx].mean(1));hit({1:98,2:160,3:228}[q]+suf,r)
        print('Astra minus Opus',('marks','good')[suf],r)
    if q!=3:
        # Verification stress controls (not study evidence). Reassign the same
        # observed grades per seed to force a hump or a flat curve.
        M=tall['a']; flat=M[:,0:1].expand_as(M);hump=M.sort(1).values[:,[0,2,4,3,1]]
        pos=sweet(hump,idx);neg=sweet(flat,idx);assert pos and not neg
        print('verification-only sweet rule controls: reassigned real grades center-high',pos,'flat',neg)
        ends=ci(vals['a'][idx].mean(1));return (ends[1]<0,ends[0]<=0<=ends[1],sweet_events)

def selector(q,grid,idx,export):
    K=len(grid[0]);n=len(grid);cut=n//3
    tiers=defaultdict(list); gap=[]
    for j,col in enumerate(zip(*grid)):
        order=sorted(col,key=lambda r:-r['conf']);gap.append(order[cut-1]['conf']-order[cut]['conf'])
        for r in order[:cut]:tiers[r['id']].append(j)
    assert min(gap)>0
    for row in grid:
        for r in row:assert '+'.join(map(dial,tiers[r['id']]))==export[r['id']]['selected']
    top=torch.tensor([[j in tiers[r['id']] for j,r in enumerate(row)] for row in grid]);others=~top
    assert (top.sum(0)==cut).all()
    print('C sheet',q,'PASS no ties, all selected TSV cells, floor per setting',cut,'smallest observed cutoff gap',min(gap))
    o,a=[torch.tensor([[r[h]==2 for r in row] for row in grid]) for h in ('o','a')]
    absent=torch.tensor([['愛你' not in r['t'] for r in row] for row in grid]); l=165 if q==2 else 233
    diffs=[];success=False
    for j,(name,good) in enumerate(zip(['opus','astra','both'],[o,a,o&a])):
        def prop(mask):
            counts=torch.stack(((mask&good).sum(1),mask.sum(1)),1)
            sums=counts.sum(0);res=counts[idx].sum(1)
            return frac(sums[0],int(sums[1])),int(sums[0])/int(sums[1]),res[:,0].double()/res[:,1]
        ta,pa,ba=prop(top);tb,pb,bb=prop(others);delta=pa-pb;bs=ba-bb;diffs.append((delta,bs))
        stat=val(delta,bs);hit(l+3*j,name+' good | surest '+ta,'vs rest '+tb,'gain '+stat)
        print(name,'top',ta,'vs rest',tb,'gain',stat)
        for t in range(K):
            hit(l+3*j+1,f'{t/4:g}: {int((good&top)[:,t].sum())}/{cut} vs {int((good&others)[:,t].sum())}/{n-cut}')
        if j==1:success=delta>=.10 and ci(bs)[0]>0
        for i,mask in enumerate([top,others]):
            m=mask&absent;rr=frac((m&good).sum(),int(m.sum()))
            hit(l+10+i,('Opus','Astra','both')[j]+' '+rr)
            if j==2:print('both without 愛你',('top','rest')[i],rr)
    contrast=val(diffs[1][0]-diffs[0][0],diffs[1][1]-diffs[0][1]);hit(l+8,'selection gain '+contrast);print('difference in gains',contrast)
    # Extra negative control: permute complete seed grade-vectors within sheet
    # against the fixed confidence tiers, preserving arm rates and dependence.
    order=torch.rand((B,n),generator=rng(793),dtype=T).sort(1).indices
    count=(a[order]&top).sum((1,2)); g=count.double()/int(top.sum())-(a.sum()-count).double()/int(others.sum())
    print('verification-only Astra null, seed vector shuffle: mean/band',val(g.mean(),g),'as high as observed',frac((g>=diffs[1][0]-1e-12).sum(),B))
    print('verification-only extension gain SE' if q==3 else 'verification-only main gain SE',f'{float(diffs[1][1].std()):.4f}')
    return success

def cues(q,grid):
    def repeated(r):
        t=r['t'];return 1-Fraction(len(set(zip(t,t[1:]))),len(t)-1)
    base=[0,102,182,250][q]
    for j,fn in enumerate([lambda r:r['guess'],repeated]):
        d=[fn(col[-1])-fn(col[0]) for col in grid];w=sum(1 if u>0 else .5 if u==0 else 0 for u in d)
        result=f'{float(w):.1f}/{len(d)}';hit(base+2*j,result,f'ties {d.count(0)}')
        print('sheet',q,('Opus guess','repeat bigram excess')[j],'last > first (half ties)',result,'ties',d.count(0))
    count=sum(r['guess']==i for row in grid for i,r in enumerate(row));hit(base+1,frac(count,len(grid)*len(grid[0])))

def main():
    assert sha(HOME/'independent.json') in text(HOME/'evidence.txt')
    print(text(HOME/'evidence.txt'))
    print('verifier stats script',sha(HOME/'analyze.py'),'CPU threads',torch.get_num_threads(),'draws',B,'95% intervals; original seed sequence, order statistics 251 and 9750')
    scan(); rows=doc(HOME/'independent.json'); export={x['id']:x for x in csv.DictReader(lines(R/'paired.tsv'),delimiter='\t')}
    a={};b={};c={};total=0
    for q in (0,1,2,3):
        pool=[r for r in rows if r['q']==q]; seeds=sorted(set(r['s'] for r in pool));n=len(seeds)
        idx=torch.randint(0,n,(B,n),generator=rng())
        a[q]=agreement(pool,q,seeds,idx)
        if not q:continue
        K=5 if q<3 else 3
        cells={(r['s'],i):r for r in pool for i in r['at']}
        assert len(cells)==sum(len(r['at']) for r in pool)==n*K
        grid=[[cells[s,i] for i in range(K)] for s in seeds];total+=len(cells)
        b[q]=curve(q,grid,idx);cues(q,grid)
        if q>1:c[q]=selector(q,grid,idx,export)
    assert total==1260;print('expanded matched cells',total,'controls excluded; intervals resample whole seeds, not cells')
    nonesweet=not any(b[1][2]+b[2][2]); p3=b[1][0] and nonesweet
    chk=[a[1],a[2],b[2][0],b[1][1],nonesweet,c[3]]
    rating='REPLICATED' if all(chk) else 'PARTIALLY' if any(chk) else 'FAILED'
    print('A poem, A stanza, B stanza negative, B poem unresolved, B neither sweet, C extension:',chk)
    for key,t in zip(['A_poem','A_stanza','B_stanza_negative','B_poem_unresolved','B_neither_sweet','C_extension'],chk):hit(272,repr(key)+': '+str(t))
    hit(271,'D38 P3',str(p3));result=f'{rating} {sum(chk)}/{len(chk)}';hit(273,result)
    print('D38 P3 under reread',p3,'reread result',result)
    assert not differences,differences
    print('PASS contextual checks of source output:',sum(checks.values()),'fragments across',len(checks),'lines. Literal and semantic audit in addition to reconstruction.')
    assert sha(W)==expected;print('weight hash end',sha(W));print('ALL INDEPENDENT TESTS PASS')
if __name__=='__main__':
    with open('output.txt','w',encoding='utf-8',buffering=1) as f,redirect_stdout(f):main()
    print('Verified, output.txt',sha(HOME/'output.txt'))
